"""A* implementations for the unweighted maze and weighted terrain tasks."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
from typing import Callable, Iterable, Sequence

Point = tuple[int, int]
Grid = Sequence[Sequence[object]]


@dataclass
class SearchStats:
    """Statistics collected during one A* run."""

    visited_nodes: int = 0
    generated_nodes: int = 0
    max_frontier_size: int = 0
    path_cost: int = 0


class _SearchFrontier:
    """Small wrapper around a priority queue with deterministic tie-breaking."""

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, int, Point]] = []
        self._sequence = itertools.count()
        self.size = 0
        self.max_size = 0

    def push(self, f_cost: int, h_cost: int, node: Point) -> None:
        heapq.heappush(
            self._heap, (f_cost, h_cost, next(self._sequence), node)
        )
        self.size += 1
        self.max_size = max(self.max_size, self.size)

    def pop(self) -> tuple[int, int, Point]:
        f_cost, h_cost, _, node = heapq.heappop(self._heap)
        self.size -= 1
        return f_cost, h_cost, node

    def __bool__(self) -> bool:
        return bool(self._heap)


def _validate_point(point: Point, grid: Grid, label: str) -> None:
    if not isinstance(point, tuple) or len(point) != 2:
        raise ValueError(f"{label} must be a tuple (row, col)")
    if not grid:
        raise ValueError("grid must not be empty")
    rows, cols = len(grid), len(grid[0])
    if any(len(row) != cols for row in grid):
        raise ValueError("grid must be rectangular")
    row, col = point
    if not isinstance(row, int) or not isinstance(col, int):
        raise ValueError(f"{label} coordinates must be integers")
    if not (0 <= row < rows and 0 <= col < cols):
        raise ValueError(f"{label} {point} is outside the grid")


def _is_blocked(cell: object) -> bool:
    return str(cell).upper() == "X"


def _manhattan(a: Point, b: Point) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _terrain_cost(cell: object, is_goal: bool) -> int:
    if _is_blocked(cell):
        raise ValueError("blocked cells do not have a terrain cost")
    if is_goal:
        return 0
    if isinstance(cell, int):
        if cell < 0:
            raise ValueError("terrain costs must be non-negative")
        return cell
    try:
        cost = int(str(cell))
    except (TypeError, ValueError):
        # Start, treasure, and other special cells have the stated base cost 1.
        return 1
    if cost < 0:
        raise ValueError("terrain costs must be non-negative")
    return cost


def _minimum_entry_cost(grid: Grid, goal: Point) -> int:
    costs = []
    for row, cells in enumerate(grid):
        for col, cell in enumerate(cells):
            if (row, col) != goal and not _is_blocked(cell):
                costs.append(_terrain_cost(cell, is_goal=False))
    return min(costs, default=1)


def _reconstruct_path(
    came_from: dict[Point, Point], start: Point, goal: Point
) -> list[Point]:
    path = [goal]
    while path[-1] != start:
        path.append(came_from[path[-1]])
    path.reverse()
    return path


def _coordinate_a_star(
    start: Point,
    goal: Point,
    grid: Grid,
    neighbor_cost: Callable[[Point, object], int],
    heuristic: Callable[[Point], int],
) -> tuple[list[Point], SearchStats]:
    stats = SearchStats()
    _validate_point(start, grid, "start")
    _validate_point(goal, grid, "goal")

    start_cell = grid[start[0]][start[1]]
    goal_cell = grid[goal[0]][goal[1]]
    if _is_blocked(start_cell) or _is_blocked(goal_cell):
        return [], stats
    if start == goal:
        return [start], stats

    frontier = _SearchFrontier()
    frontier.push(heuristic(start), heuristic(start), start)
    best_g: dict[Point, int] = {start: 0}
    came_from: dict[Point, Point] = {}
    closed: set[Point] = set()
    rows, cols = len(grid), len(grid[0])

    while frontier:
        _, _, current = frontier.pop()
        if current in closed:
            continue
        closed.add(current)
        stats.visited_nodes += 1
        current_g = best_g[current]

        if current == goal:
            stats.max_frontier_size = frontier.max_size
            stats.path_cost = current_g
            return _reconstruct_path(came_from, start, goal), stats

        row, col = current
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbor = (row + dr, col + dc)
            if not (0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols):
                continue
            cell = grid[neighbor[0]][neighbor[1]]
            if _is_blocked(cell):
                continue

            tentative_g = current_g + neighbor_cost(neighbor, cell)
            if tentative_g >= best_g.get(neighbor, float("inf")):
                continue

            came_from[neighbor] = current
            best_g[neighbor] = tentative_g
            h_cost = heuristic(neighbor)
            frontier.push(tentative_g + h_cost, h_cost, neighbor)
            stats.generated_nodes += 1

    stats.max_frontier_size = frontier.max_size
    return [], stats


def a_star_with_stats(
    start: Point,
    goal: Point,
    grid: Grid,
    heuristic: str = "manhattan",
) -> tuple[list[Point], SearchStats]:
    """Find an unweighted maze path and return search statistics.

    ``heuristic="zero"`` reduces A* to Dijkstra's algorithm and is useful for
    the required controlled comparison with the Manhattan-distance heuristic.
    """

    if heuristic not in {"manhattan", "zero"}:
        raise ValueError("heuristic must be 'manhattan' or 'zero'")

    def h(node: Point) -> int:
        if heuristic == "zero":
            return 0
        return _manhattan(node, goal)

    return _coordinate_a_star(
        start=start,
        goal=goal,
        grid=grid,
        neighbor_cost=lambda _point, _cell: 1,
        heuristic=h,
    )


def a_star(
    start: Point,
    goal: Point,
    grid: Grid,
    heuristic: str = "manhattan",
) -> list[Point]:
    """Return an unweighted shortest path, or ``[]`` if no path exists."""

    return a_star_with_stats(start, goal, grid, heuristic)[0]


def weighted_a_star_with_stats(
    start: Point,
    goal: Point,
    grid: Grid,
    heuristic: str = "terrain",
) -> tuple[list[Point], SearchStats]:
    """Find a minimum-cost path where entering a cell costs its terrain value.

    The goal's entry cost is zero, as required by the assignment. The default
    heuristic is Manhattan distance times the minimum passable entry cost.
    This remains admissible because every real move has at least that cost.
    """

    if heuristic not in {"terrain", "zero"}:
        raise ValueError("heuristic must be 'terrain' or 'zero'")

    _validate_point(start, grid, "start")
    _validate_point(goal, grid, "goal")
    min_cost = _minimum_entry_cost(grid, goal)

    def h(node: Point) -> int:
        if heuristic == "zero":
            return 0
        return min_cost * _manhattan(node, goal)

    return _coordinate_a_star(
        start=start,
        goal=goal,
        grid=grid,
        neighbor_cost=lambda point, cell: _terrain_cost(
            cell, is_goal=point == goal
        ),
        heuristic=h,
    )


def weighted_a_star(
    start: Point,
    goal: Point,
    grid: Grid,
) -> int:
    """Return the minimum movement cost, or ``-1`` if no path exists."""

    path, stats = weighted_a_star_with_stats(start, goal, grid)
    return stats.path_cost if path else -1


def path_cost(
    path: Iterable[Point],
    grid: Grid,
    weighted: bool = False,
) -> int:
    """Compute a path's movement cost; useful for tests and experimentation."""

    points = list(path)
    if not points:
        return 0
    if not weighted:
        return len(points) - 1
    return sum(
        _terrain_cost(
            grid[node[0]][node[1]],
            is_goal=index == len(points) - 1,
        )
        for index, node in enumerate(points[1:], start=1)
    )
