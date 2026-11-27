"""Dense raw-turn seeding, bounded graph expansion and whole-turn packing."""

from collections import Counter
from heapq import heappop, heappush
from itertools import count
from typing import Sequence

from .graph import GraphView
from .index import cosine, terms
from .types import Edge, Evidence, Node, SearchConfig, SearchResult, TokenCounter, Turn


def traversal_priority(edge: Edge, question_terms: set[str], target: Node) -> float:
    if edge.relation == "entity":
        entities = {token for name in target.description.entities for token in terms(name)}
        return min(1.0, edge.weight + (.15 if entities & question_terms else 0))
    return edge.weight


def search(
    query: str, query_vector: Sequence[float], records: list[tuple[Turn, tuple[float, ...]]],
    graph: GraphView | None, config: SearchConfig, counter: TokenCounter,
) -> SearchResult:
    turns = {turn.id: turn for turn, _ in records}
    raw_scores = {turn.id: cosine(query_vector, vector) for turn, vector in records}
    rank = {uid: position for position, uid in enumerate(turns)}
    ranked = sorted(turns, key=lambda uid: (-raw_scores[uid], rank[uid]))
    seeds = ranked[:min(config.seed_k, config.max_candidates)]
    protected = seeds[:config.protected_seeds]
    protected_set = set(protected)
    candidates = {uid: (raw_scores[uid], ()) for uid in seeds}
    expanded: dict[str, tuple[Node, float, tuple[Edge, ...]]] = {}

    def admit(uid, score, path):
        if uid in candidates:
            if score > candidates[uid][0]:
                candidates[uid] = (score, path)
            return
        if len(candidates) == config.max_candidates:
            weakest = min((ref for ref in candidates if ref not in protected_set),
                          key=lambda ref: (candidates[ref][0], -rank[ref]), default=None)
            if weakest is None or (score, -rank[uid]) <= (candidates[weakest][0], -rank[weakest]):
                return
            del candidates[weakest]
        candidates[uid] = (score, path)

    if graph is not None and seeds:
        scenes = graph.seeds(seeds)
        question_terms = set(terms(query))
        queue, sequence = [], count()
        states = {}

        def enqueue(node, depth, strength, path):
            state = (node.id, depth)
            if strength > states.get(state, -1.0):
                states[state] = strength
                heappush(queue, (-strength, depth, next(sequence), node, path))

        for uid in seeds:
            if uid in scenes:
                enqueue(scenes[uid], 0, (1.0 + raw_scores[uid]) / 2, ())

        while queue and len(expanded) < config.max_nodes:
            negative, depth, _, node, path = heappop(queue)
            strength = -negative
            uid = node.id
            if uid in expanded:
                continue
            expanded[uid] = (node, strength, path)
            if not node.children:
                for ref in node.source_ids:
                    if ref in turns and ref not in protected_set:
                        evidence_path = path or (Edge(uid, ref, "hierarchy", 1.0, "Turn in the seed scene"),)
                        if path or ref not in candidates:
                            admit(ref, raw_scores[ref] + config.graph_weight * strength, evidence_path)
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
                    enqueue(target, depth + 1, strength * (.9 * weight), (*path, edge))

    selected, blocks = [], []

    def offer(item: Evidence, block: str) -> bool:
        if counter.count("\n\n".join([*blocks, block])) > config.budget:
            return False
        selected.append(item)
        blocks.append(block)
        return True

    order = [*protected, *sorted((uid for uid in candidates if uid not in protected_set),
                                key=lambda uid: (-candidates[uid][0], rank[uid]))]
    for uid in order:
        turn = turns[uid]
        score, path = candidates[uid]
        offer(Evidence("turn", uid, (uid,), turn.text, score, path), turn.render())

    if config.summaries:
        # Prefer local annotations with explicit source pointers after verbatim evidence.
        for uid, (node, strength, path) in sorted(expanded.items(), key=lambda item: (-item[1][1], item[0])):
            summary = node.description.summary
            refs = ", ".join(node.source_ids)
            offer(Evidence("summary", uid, node.source_ids, summary, strength, path),
                  f"[Summary | sources: {refs}] {summary}")

    context = "\n\n".join(blocks)
    return SearchResult(tuple(selected), context, counter.count(context) if context else 0,
                        len(candidates), len(expanded))
