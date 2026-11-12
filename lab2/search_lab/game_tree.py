"""Minimax and alpha-beta search for an alternating MAX/MIN game tree."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import inf
from typing import Any, Callable


@dataclass
class TreeNode:
    value: int | float | None = None
    children: list["TreeNode"] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.children is None:
            self.children = []

    @property
    def is_leaf(self) -> bool:
        return not self.children


@dataclass
class GameSearchStats:
    visited_nodes: int = 0
    leaf_evaluations: int = 0
    pruned_children: int = 0


def _leaf_value(node: TreeNode) -> int | float:
    if node.value is None:
        raise ValueError("a leaf node must have a numeric value")
    return node.value


def minimax_value(
    root: TreeNode,
    *,
    is_maximizing: bool = True,
    stats: GameSearchStats | None = None,
) -> int | float:
    """Evaluate a game tree without pruning."""

    own_stats = stats is None
    metrics = stats if stats is not None else GameSearchStats()
    metrics.visited_nodes += 1

    if root.is_leaf:
        metrics.leaf_evaluations += 1
        return _leaf_value(root)

    values = (
        minimax_value(
            child, is_maximizing=not is_maximizing, stats=metrics
        )
        for child in root.children
    )
    return max(values) if is_maximizing else min(values)


def alpha_beta_value(
    root: TreeNode,
    *,
    is_maximizing: bool = True,
    alpha: float = -inf,
    beta: float = inf,
    stats: GameSearchStats | None = None,
) -> int | float:
    """Evaluate a game tree with standard alpha-beta cutoffs."""

    metrics = stats if stats is not None else GameSearchStats()
    metrics.visited_nodes += 1

    if root.is_leaf:
        metrics.leaf_evaluations += 1
        return _leaf_value(root)

    if is_maximizing:
        best = -inf
        for index, child in enumerate(root.children):
            best = max(
                best,
                alpha_beta_value(
                    child,
                    is_maximizing=False,
                    alpha=alpha,
                    beta=beta,
                    stats=metrics,
                ),
            )
            alpha = max(alpha, best)
            if alpha >= beta:
                metrics.pruned_children += len(root.children) - index - 1
                break
        return best

    best = inf
    for index, child in enumerate(root.children):
        best = min(
            best,
            alpha_beta_value(
                child,
                is_maximizing=True,
                alpha=alpha,
                beta=beta,
                stats=metrics,
            ),
        )
        beta = min(beta, best)
        if alpha >= beta:
            metrics.pruned_children += len(root.children) - index - 1
            break
    return best


def tree_to_dict(root: TreeNode, *, is_maximizing: bool = True) -> dict[str, Any]:
    """Serialize a tree using the JSON shape from the assignment."""

    if root.is_leaf:
        return {"value": _leaf_value(root)}
    return {
        "is_maximizing_player": is_maximizing,
        "children": [
            tree_to_dict(child, is_maximizing=not is_maximizing)
            for child in root.children
        ],
    }


def _from_payload(payload: dict[str, Any]) -> TreeNode:
    if "children" in payload:
        return TreeNode(
            children=[_from_payload(child) for child in payload["children"]]
        )
    if "value" not in payload:
        raise ValueError("each node needs either children or value")
    return TreeNode(value=payload["value"])


def tree_from_dict(payload: dict[str, Any] | None = None) -> TreeNode:
    """Build a tree from either a tree node or the sample's wrapper object."""

    if payload is None:
        payload = SAMPLE_TREE_JSON
    if "tree_structure" in payload:
        payload = payload["tree_structure"]
    return _from_payload(payload)


def _descendant_bounds(node: TreeNode) -> tuple[float, float]:
    if node.is_leaf:
        value = float(_leaf_value(node))
        return value, value
    bounds = [_descendant_bounds(child) for child in node.children]
    return min(low for low, _ in bounds), max(high for _, high in bounds)


def ordered_copy(
    root: TreeNode,
    order: Callable[[TreeNode], tuple[float, float]] | str = "left_to_right",
    *,
    is_maximizing: bool = True,
) -> TreeNode:
    """Copy a tree and order each node's children for a controlled experiment."""

    if root.is_leaf:
        return TreeNode(value=root.value)

    children = [
        ordered_copy(
            child,
            order,
            is_maximizing=not is_maximizing,
        )
        for child in root.children
    ]
    if order != "left_to_right":
        if order == "high_first":
            children.sort(key=_descendant_bounds, reverse=True)
        elif order == "low_first":
            children.sort(key=_descendant_bounds)
        elif order == "random":
            raise ValueError("'random' is not deterministic; pass a callable")
        elif callable(order):
            children.sort(key=order)
        else:
            raise ValueError(
                "order must be 'left_to_right', 'high_first', 'low_first', "
                "or a callable"
            )
    return TreeNode(children=children)


SAMPLE_TREE_JSON: dict[str, Any] = {
    "tree_structure": {
        "is_maximizing_player": True,
        "children": [
            {
                "is_maximizing_player": False,
                "children": [
                    {
                        "is_maximizing_player": True,
                        "children": [{"value": 3}, {"value": 5}],
                    },
                    {
                        "is_maximizing_player": True,
                        "children": [{"value": 6}, {"value": 9}],
                    },
                ],
            },
            {
                "is_maximizing_player": False,
                "children": [
                    {
                        "is_maximizing_player": True,
                        "children": [{"value": 6}, {"value": 9}],
                    },
                    {
                        "is_maximizing_player": True,
                        "children": [{"value": 1}, {"value": 2}],
                    },
                ],
            },
        ],
    }
}
