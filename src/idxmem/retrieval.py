"""Graph expansion on top of the hierarchical ranking (SearchConfig(strategy="graph")) and the flat dense baseline
(strategy="dense").

Graph expansion never replaces the hierarchical ranking; it adjusts it. The walk starts at the leaf scenes of the top
seed_k turns of the hierarchical ranking and follows hierarchy and typed links (question-term entity boost; hop, node
and neighbor limits). A turn t reached with walk strength s from seed o gets

    max(h_t, min(h_t + graph_weight * s, h_o))

where h is the hierarchical score (fused channels minus the length cost): the walk never lowers a score and never lifts
a turn above the seed that reached it. Nothing is evicted; every turn keeps a place in the order (adjusted score, ties in
hierarchical order), which is then selected, organized and packed exactly as hierarchical search does. With
graph_weight 0 the result equals hierarchical search.

The dense baseline packs whole raw turns in cosine order until the budget is full (no index, no walk)."""

from collections import Counter
from heapq import heappop, heappush
from itertools import count
from typing import Sequence

import numpy as np

from .graph import GraphView
from .index import cosine, terms
from .types import Edge, Evidence, Node, SearchConfig, SearchResult, TokenCounter, Turn


def traversal_priority(edge: Edge, question_terms: set[str], target: Node) -> float:
    if edge.relation == "entity":
        entities = {token for name in target.description.entities for token in terms(name)}
        return min(1.0, edge.weight + (.15 if entities & question_terms else 0))
    return edge.weight


def graph_scores(
    query: str, scores: np.ndarray, cosines: np.ndarray, ids: Sequence[str], graph: GraphView, config: SearchConfig,
) -> tuple[np.ndarray, dict[str, tuple[Edge, ...]], int]:
    """Hierarchical scores adjusted along the walk from the top seed_k turns, the walk path of every lifted turn, and the
    number of expanded graph nodes."""
    scores = np.asarray(scores, dtype=float)
    adjusted = scores.copy()
    paths: dict[str, tuple[Edge, ...]] = {}
    if not len(ids) or not config.graph_weight:
        return adjusted, paths, 0
    position = {uid: i for i, uid in enumerate(ids)}
    seeds = [ids[i] for i in np.argsort(-scores, kind="stable")[:config.seed_k]]
    scenes = graph.seeds(seeds)
    question_terms = set(terms(query))
    queue, sequence = [], count()
    states: dict[tuple[str, int], float] = {}
    expanded: set[str] = set()

    def enqueue(node, depth, strength, path, origin):
        state = (node.id, depth)
        if strength > states.get(state, -1.0):
            states[state] = strength
            heappush(queue, (-strength, depth, next(sequence), node, path, origin))

    for uid in seeds:
        if uid in scenes:
            enqueue(scenes[uid], 0, (1.0 + float(cosines[position[uid]])) / 2, (), uid)

    while queue and len(expanded) < config.max_nodes:
        negative, depth, _, node, path, origin = heappop(queue)
        strength = -negative
        if node.id in expanded:
            continue
        expanded.add(node.id)
        if not node.children:
            ceiling = scores[position[origin]]
            for ref in node.source_ids:
                if ref in position and ref != origin:
                    i = position[ref]
                    value = max(scores[i], min(scores[i] + config.graph_weight * strength, ceiling))
                    if value > adjusted[i]:
                        adjusted[i] = value
                        paths[ref] = path or (Edge(node.id, ref, "hierarchy", 1.0, "Turn in the seed scene"),)
        if depth == config.hops:
            continue
        adjacency = graph.neighbors(node, config.relations)
        neighbors = [(edge, target) for edge, target in adjacency if edge.relation == "hierarchy"]
        counts = Counter()
        typed = sorted(((edge, target) for edge, target in adjacency if edge.relation != "hierarchy"),
                       key=lambda link: (-traversal_priority(link[0], question_terms, link[1]),
                                         link[0].relation, link[0].target))
        for edge, target in typed:
            if counts[edge.relation] < config.neighbors_per_type:
                neighbors.append((edge, target))
                counts[edge.relation] += 1
        for edge, target in neighbors:
            if edge.target not in expanded:
                weight = traversal_priority(edge, question_terms, target)
                enqueue(target, depth + 1, strength * (.9 * weight), (*path, edge), origin)
    return adjusted, paths, len(expanded)


def graph_order(scores: np.ndarray, adjusted: np.ndarray) -> np.ndarray:
    """Turn positions by adjusted score, ties in hierarchical order (the stable order of the unadjusted scores)."""
    scores = np.asarray(scores, dtype=float)
    rank = np.empty(len(scores), dtype=np.int64)
    rank[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
    return np.lexsort((rank, -np.asarray(adjusted, dtype=float)))


def dense_search(
    query_vector: Sequence[float], records: list[tuple[Turn, tuple[float, ...]]], config: SearchConfig,
    counter: TokenCounter,
) -> SearchResult:
    """Whole raw turns in cosine order (ties in turn order) until the budget is full."""
    scores = [cosine(query_vector, vector) for _, vector in records]
    order = sorted(range(len(records)), key=lambda i: (-scores[i], i))
    selected, blocks = [], []
    for i in order:
        turn = records[i][0]
        block = turn.render()
        if counter.count("\n\n".join([*blocks, block])) > config.budget:
            continue
        selected.append(Evidence("turn", turn.id, (turn.id,), turn.text, scores[i]))
        blocks.append(block)
    context = "\n\n".join(blocks)
    return SearchResult(tuple(selected), context, counter.count(context) if context else 0, len(records), 0)
