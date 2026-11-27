"""Contracts for versioned graph projections and bounded graph reads."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence, TypeVar

from .types import Edge, Node, Relation


T = TypeVar("T")
Neighbors = list[tuple[Edge, Node]]


class GraphBackendError(RuntimeError):
    """The secondary backend cannot provide a consistent graph for this read or sync."""


@dataclass(frozen=True, slots=True)
class GraphVersion:
    sequence: int
    stamp: str


@dataclass(frozen=True, slots=True)
class GraphDelta:
    nodes: tuple[Node, ...]
    removed: tuple[str, ...]
    edge_sources: tuple[str, ...]
    edges: tuple[Edge, ...]


class GraphView(Protocol):
    def seeds(self, turn_ids: Sequence[str]) -> dict[str, Node]: ...

    def neighbors(self, node: Node, relations: Sequence[Relation]) -> Neighbors: ...


class GraphStore(Protocol):
    def version(self, bank: str) -> GraphVersion | None: ...

    def publish(self, bank: str, previous: GraphVersion | None, version: GraphVersion, delta: GraphDelta) -> None: ...

    def read(self, bank: str, version: GraphVersion, search: Callable[[GraphView], T]) -> T: ...


def hierarchy_neighbors(node: Node, children: Sequence[Node], parent: Node | None) -> Neighbors:
    members = [*children, *([parent] if parent is not None else [])]
    return [(Edge(node.id, item.id, "hierarchy", .8, "Same session"), item) for item in members]


class LocalGraph:
    def __init__(self, nodes: dict[str, Node], edges: Sequence[Edge]):
        self.nodes = nodes
        self.parents = {ref: node for node in nodes.values() for ref in node.children}
        self.edges: dict[str, list[Edge]] = defaultdict(list)
        for edge in edges:
            self.edges[edge.source].append(edge)

    def seeds(self, turn_ids: Sequence[str]) -> dict[str, Node]:
        remaining = set(turn_ids)
        return {uid: node for node in self.nodes.values() if not node.children
                for uid in node.source_ids if uid in remaining}

    def neighbors(self, node: Node, relations: Sequence[Relation]) -> Neighbors:
        hierarchy = hierarchy_neighbors(node, [self.nodes[uid] for uid in node.children], self.parents.get(node.id))
        return [*hierarchy, *((edge, self.nodes[edge.target]) for edge in self.edges[node.id]
                              if edge.relation in relations)]
