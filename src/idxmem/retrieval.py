"""Dense raw-turn seeding, bounded graph expansion and whole-turn packing (SearchConfig(strategy="graph")).

Every dense seed is kept. A turn reached through the walk scores its raw cosine plus graph_weight times the walk
strength, but never more than the seed whose scene started the walk, so walk candidates rank at or below their seed.
max_candidates bounds the seeds plus the walk candidates; when it is reached, the weakest walk candidate is replaced,
never a seed. Candidates are packed first (the top protected_seeds seeds, then by score, a seed before a walk candidate
of equal score), then the remaining turns in raw-cosine order until the budget is full."""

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
    seeds = ranked[:config.seed_k]
    seed_set = set(seeds)
    protected = seeds[:config.protected_seeds]
    protected_set = set(protected)
    candidates = {uid: (raw_scores[uid], ()) for uid in seeds}
    walk_slots = max(0, config.max_candidates - len(seeds))
    expanded: dict[str, tuple[Node, float, tuple[Edge, ...]]] = {}

    def admit(uid, score, path):
        if uid in candidates:
            if score > candidates[uid][0]:
                candidates[uid] = (score, path)
            return
        if len(candidates) - len(seed_set) >= walk_slots:
            weakest = min((ref for ref in candidates if ref not in seed_set),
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

        def enqueue(node, depth, strength, path, origin):
            state = (node.id, depth)
            if strength > states.get(state, -1.0):
                states[state] = strength
                heappush(queue, (-strength, depth, next(sequence), node, path, origin))

        for uid in seeds:
            if uid in scenes:
                enqueue(scenes[uid], 0, (1.0 + raw_scores[uid]) / 2, (), uid)

        while queue and len(expanded) < config.max_nodes:
            negative, depth, _, node, path, origin = heappop(queue)
            strength = -negative
            uid = node.id
            if uid in expanded:
                continue
            expanded[uid] = (node, strength, path)
            if not node.children:
                ceiling = raw_scores[origin]
                for ref in node.source_ids:
                    if ref in turns and ref != origin:
                        evidence_path = path or (Edge(uid, ref, "hierarchy", 1.0, "Turn in the seed scene"),)
                        admit(ref, min(raw_scores[ref] + config.graph_weight * strength, ceiling), evidence_path)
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

    selected, blocks = [], []

    def offer(item: Evidence, block: str) -> bool:
        if counter.count("\n\n".join([*blocks, block])) > config.budget:
            return False
        selected.append(item)
        blocks.append(block)
        return True

    order = [*protected, *sorted((uid for uid in candidates if uid not in protected_set),
                                key=lambda uid: (-candidates[uid][0], uid not in seed_set, rank[uid]))]
    for uid in order:
        turn = turns[uid]
        score, path = candidates[uid]
        offer(Evidence("turn", uid, (uid,), turn.text, score, path), turn.render())
    for uid in ranked:
        if uid not in candidates:
            turn = turns[uid]
            offer(Evidence("turn", uid, (uid,), turn.text, raw_scores[uid]), turn.render())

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
