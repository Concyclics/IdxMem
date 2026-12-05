"""Hierarchical-key retrieval: the frozen IdxMem query path (no LLM call before answering).

Every raw turn is scored by fusing z-scored channels that the hierarchical index provides:

    z(turn cosine) + w_scene z(leaf-scene summary cosine) + w_session z(session max) + w_lex z(BM25)
      + w_stmt z(per-turn statement cosine) [+ w_facet z(facet cosine)] - length_cost * tokens / budget

The optional facet layer groups build-time typed facts that share a normalized subject and a relation cluster across
sessions; it is used only when the question names the subject of its closest facet. Under small budgets, turns ranked
below the raw share are given as their compact build-time statements, grouped per session. The selected evidence is
then organized (rank order, time order, or relation groups) and may carry annotations (possibly conflicting
statements, standing user instructions, a session outline for questions about order or overall progress).

Packing (v2, `SearchConfig.refill`): the annotations are paid for before selection and the leftover budget is refilled.
The selection budget is the largest one (to 8 tokens) at which the organized evidence plus annotations fits the budget
without dropping an item. With refill off, selection uses the whole budget and the lowest-ranked items are dropped until
the annotations fit (the 2026-12-03 packing, which can leave budget unused).
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import md5
import math
import re
from typing import Callable, Sequence

import numpy as np

from .graph import GraphView
from .retrieval import graph_order, graph_scores
from .types import Edge, Evidence, Node, SearchConfig, SearchResult, TokenCounter, Turn


TOKEN = re.compile(r"[a-z0-9]+")
STOP = frozenset(
    "a an the of to in on at for and or is are was were be been do does did have has had i you he she it we they me my "
    "your his her their our what which who whom when where why how that this these those with from as by about into after "
    "before would could should can will not any some more most than then there here".split())
SELF = {"i", "me", "my", "myself", "the user", "user", "speaker", "the speaker"}
NEGATION = re.compile(r"\b(never|has not|have not|hasn't|haven't|had not|not yet|did not|didn't|does not|doesn't)\b", re.I)
INSTRUCTION = re.compile(r"\b(requests?|requested|asked|wants) that\b|\binstruction (regarding|on|to|for)\b|"
                         r"\bwhen (asking|asked|they ask|the user asks) about\b", re.I)
GLOBAL = re.compile(r"\b(order|chronolog\w*|sequence|throughout|across (our|all|the|my)|over (the course|time)|summar\w*|"
                    r"overview|progress(ed)? (of|over|through)|evolv\w*|journey|timeline|"
                    r"all (the )?(our )?(conversations|discussions|sessions))\b", re.I)
GENERIC = frozenset("user users project projects never not yet has have had did does starting scratch written handled working "
                    "work using used use want wants app application started start currently also really still".split())
INSTRUCTIONS_HEAD = "[Standing instructions and preferences the user stated earlier]"
OUTLINE_HEAD = "[Outline of related sessions in time order (session summaries)]"
CONFLICT_HEAD = "[Possibly conflicting statements about the same topic | shown earlier to later]"


def words(text: str) -> list[str]:
    return [w for w in TOKEN.findall(text.lower()) if w not in STOP]


def zscore(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-9 else 1)


def bm25(docs: Sequence[str], query: str) -> np.ndarray:
    bags = [Counter(words(d)) for d in docs]
    lengths = np.array([max(1, sum(b.values())) for b in bags], dtype=float)
    average = lengths.mean() if len(docs) else 1.0
    df = Counter(w for b in bags for w in b)
    out = np.zeros(len(docs))
    for w in set(words(query)):
        if w not in df:
            continue
        idf = math.log(1 + (len(docs) - df[w] + .5) / (df[w] + .5))
        for i, b in enumerate(bags):
            f = b.get(w)
            if f:
                out[i] += idf * f * 2.2 / (f + 1.2 * (1 - .75 + .75 * lengths[i] / average))
    return out


def normalize_subject(subject: str) -> str:
    s = re.sub(r"'s$", "", subject.strip().lower())
    return "user" if s in SELF else s


def content_terms(text: str) -> set[str]:
    return {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in words(text)} - GENERIC


@dataclass
class Facets:
    """Facet layer: facts sharing (normalized subject, relation cluster); members are turn positions."""
    keys: list[tuple[str, int]]
    texts: list[str]
    members: list[list[int]]
    vectors: np.ndarray


def cluster_relations(relations: Sequence[str], theta: float, embed: Callable[[Sequence[str]], np.ndarray]):
    """Greedy leader clustering of relation strings by embedding cosine; frequent strings lead (ties: first seen)."""
    keys = [k for k, _ in Counter(relations).most_common()]
    if not keys:
        return {}, {}
    vectors = embed([k.replace("_", " ") for k in keys])
    leaders, cid = [], {}
    for i, k in enumerate(keys):
        if leaders:
            sims = vectors[leaders] @ vectors[i]
            j = int(np.argmax(sims))
            if sims[j] >= theta:
                cid[k] = cid[keys[leaders[j]]]
                continue
        cid[k] = len(leaders)
        leaders.append(i)
    return cid, {cid[keys[l]]: keys[l] for l in leaders}


def facet_layer(leaves: Sequence[Node], position: dict[str, int], theta: float,
                embed: Callable[[Sequence[str]], np.ndarray]) -> Facets | None:
    facts = [(f, leaf.description.statements[f.statement].turn_id) for leaf in leaves for f in leaf.description.facts
             if 0 <= f.statement < len(leaf.description.statements)]
    facts = [(f, ref) for f, ref in facts if ref in position]
    if not facts:
        return None
    cid, label = cluster_relations([f.relation for f, _ in facts], theta, embed)
    groups: dict[tuple[str, int], set[int]] = {}
    for f, ref in facts:
        groups.setdefault((normalize_subject(f.subject), cid[f.relation]), set()).add(position[ref])
    keys = list(groups)
    texts = [f"{subject} {label[r].replace('_', ' ')}" for subject, r in keys]
    return Facets(keys, texts, [sorted(groups[k]) for k in keys], embed(texts))


def facet_gate(facets: Facets, q: np.ndarray, question: str) -> bool:
    subject = facets.keys[int(np.argmax(facets.vectors @ q))][0]
    return (subject != "user" and len(subject) > 2
            and re.search(r"(?<!\w)" + re.escape(subject) + r"(?!\w)", question.lower()) is not None)


def facet_channel(facets: Facets, q: np.ndarray, n: int) -> np.ndarray:
    scores = facets.vectors @ q
    values = np.full(n, np.nan)
    for j, members in enumerate(facets.members):
        for i in members:
            values[i] = scores[j] if np.isnan(values[i]) else max(values[i], scores[j])
    values[np.isnan(values)] = np.median(scores)
    return zscore(values)


@dataclass
class Item:
    text: str
    idx: list[int]
    rank: int
    session: str
    time: tuple
    compact: bool
    lines: list[str] = field(default_factory=list)
    head: str = ""


class Budget:
    """Token accounting over blocks joined by blank lines: a block costs its own tokens when it is the last one and the
    tokens of the block plus the delimiter otherwise (checked exactly on the final context)."""

    def __init__(self, counter: TokenCounter):
        self.counter = counter
        self.cache: dict[str, tuple[int, int]] = {}

    def lengths(self, text: str) -> tuple[int, int]:
        if text not in self.cache:
            self.cache[text] = (self.counter.count(text), self.counter.count(text + "\n\n"))
        return self.cache[text]

    def cost(self, text: str) -> int:
        return self.lengths(text)[0]


def hierarchical_search(
    question: str, query_vector: Sequence[float], records: list[tuple[Turn, tuple[float, ...]]], nodes: dict[str, Node],
    config: SearchConfig, counter: TokenCounter, embed: Callable[[Sequence[str]], np.ndarray],
    graph: GraphView | None = None,
) -> SearchResult:
    """Hierarchical-key search; with a graph view (strategy="graph"), the ranking is first adjusted along the walk from
    its top seeds (idxmem.retrieval.graph_scores)."""
    turns = [turn for turn, _ in records]
    n = len(turns)
    if not n or config.budget == 0:
        return SearchResult((), "", 0, 0, 0)
    q = np.asarray(query_vector, dtype=float)
    q = q / (np.linalg.norm(q) or 1.0)
    position = {t.id: i for i, t in enumerate(turns)}
    session_of = [t.session_id for t in turns]
    rendered = [t.render() for t in turns]
    tokens = np.array([counter.count(r) for r in rendered], dtype=float)

    turn_cos = np.asarray([v for _, v in records], dtype=float) @ q
    leaves = [node for node in nodes.values() if not node.children]
    scene = np.full(n, -1.0)
    statement = np.full(n, -1.0)
    owner, vectors, texts = [], [], []
    for leaf in leaves:
        s = float(np.dot(np.asarray(leaf.vector, dtype=float), q)) if leaf.vector else -1.0
        for ref in leaf.source_ids:
            if ref in position:
                scene[position[ref]] = max(scene[position[ref]], s)
        for st, vec in zip(leaf.description.statements, leaf.statement_vectors):
            if st.turn_id in position:
                owner.append(position[st.turn_id]); vectors.append(vec); texts.append(st.text)
    if owner:
        np.maximum.at(statement, np.array(owner), np.asarray(vectors, dtype=float) @ q)
    codes = {s: i for i, s in enumerate(dict.fromkeys(session_of))}
    sx = np.array([codes[s] for s in session_of])
    best = np.full(len(codes), -1.0)
    np.maximum.at(best, sx, turn_cos)
    session = best[sx]
    lexical = bm25(rendered, question)

    facets = facet_layer(leaves, position, config.facet_theta, embed) if config.facets else None
    use_facets = facets is not None and (not config.facet_gate or facet_gate(facets, q, question))
    fused = zscore(turn_cos) + config.scene_weight * zscore(scene) + config.session_weight * zscore(session) \
        + config.lexical_weight * zscore(lexical) + config.statement_weight * zscore(statement)
    if use_facets:
        fused = fused + config.facet_weight * facet_channel(facets, q, n)
    score = fused - config.length_cost * tokens / config.budget
    order = np.argsort(-score, kind="stable")
    paths: dict[str, tuple[Edge, ...]] = {}
    expanded = 0
    if graph is not None:
        adjusted, paths, expanded = graph_scores(question, score, turn_cos, [t.id for t in turns], graph, config)
        order = graph_order(score, adjusted)

    compact = defaultdict(list)
    for i, text in zip(owner, texts):
        compact[i].append(text.strip())
    chrono = time_keys(turns)
    budget = Budget(counter)
    share = config.compact_share if config.budget <= config.compact_max_budget else 1.0
    indexed = {position[ref] for leaf in leaves for ref in leaf.source_ids if ref in position}

    pinned = []
    if config.instructions:
        found = [(i, t, v) for i, t, v in zip(owner, texts, vectors) if INSTRUCTION.search(t)]
        if found:
            top = np.argsort(-(np.asarray([v for _, _, v in found], dtype=float) @ q), kind="stable")[:config.instructions]
            lines = list(dict.fromkeys(found[j][1].strip() for j in top))
            refs = tuple(dict.fromkeys(turns[found[j][0]].id for j in top))
            pinned.append(("annotation", INSTRUCTIONS_HEAD + "\n" + "\n".join("- " + x for x in lines), refs))
    if config.outline and GLOBAL.search(question):
        block = outline(nodes, turns, position, chrono, q, int(config.outline * config.budget), budget)
        if block:
            pinned.append(block)

    def build(cap: int) -> tuple[SearchResult | None, int]:
        items = select(order, turns, rendered, compact, chrono, cap, share, budget, indexed)
        conflicts = conflict_pairs(items, owner, texts, vectors, q) if config.conflicts else []
        groups = organize(items, config.organize, facets, q, conflicts, question)
        return render(groups, pinned, turns, config.budget, budget, len(order), paths, expanded)

    result = refill(build, config.budget) if config.refill else build(config.budget)[0]
    return result if result is not None else SearchResult((), "", 0, len(order), expanded)


def refill(build: Callable[[int], tuple[SearchResult | None, int]], cap: int, resolution: int = 8) -> SearchResult | None:
    """Largest selection budget in [0, cap] (to `resolution` tokens) at which the organized evidence and the pinned
    annotations fit `cap` without dropping an item; the search starts from cap minus the annotations' tokens, then
    bisects. Returns the fullest no-drop result seen (the whole-budget result if none exists)."""
    def evaluate(selection: int):
        result, dropped = build(selection)
        return None if result is None else (result, result.evidence_tokens, dropped == 0)

    first = evaluate(0)
    pinned = first[1] if first else 0
    best = first[:2] if first and first[2] else None
    low, high = 0, cap + 1
    start = max(0, cap - pinned)
    trial = evaluate(start)
    if trial and trial[2]:
        low = start
        best = trial[:2] if best is None or trial[1] >= best[1] else best
    else:
        high = start
    while high - low > resolution:
        middle = (low + high) // 2
        trial = evaluate(middle)
        if trial and trial[2]:
            low = middle
            if best is None or trial[1] >= best[1]:
                best = trial[:2]
        else:
            high = middle
    return best[0] if best is not None else build(cap)[0]


def time_keys(turns: Sequence[Turn]) -> list[tuple]:
    """True time order: the session's first timestamp, then session first appearance, then position."""
    first: dict[str, tuple] = {}
    for k, t in enumerate(turns):
        first.setdefault(t.session_id, (t.timestamp or "", k))
    return [(first[t.session_id], k) for k, t in enumerate(turns)]


def select(order, turns, rendered, compact, chrono, cap, share, budget, indexed=None) -> list[Item]:
    """Budgeted selection in rank order: whole raw turns while the raw part stays within share * cap, then the remaining
    ranked turns as their statements, grouped into one condensed block per session (the block must fit the cap). A
    turn that no published scene covers yet (appended after the last refresh) has no statements and competes as a raw
    turn for the whole budget."""
    items, used, blocks = [], 0, {}
    for r, i in enumerate(order):
        i = int(i)
        t = turns[i]
        bare, delimited = budget.lengths(rendered[i])
        limit = share * cap if indexed is None or i in indexed else cap
        if used + bare <= limit:
            items.append(Item(rendered[i], [i], r, t.session_id, chrono[i], False))
            used += delimited
            continue
        if share >= 1 or i not in compact:
            continue
        block = blocks.get(t.session_id)
        head = block.head if block else t.session_header() + " (condensed)"
        lines = (block.lines if block else []) + [t.statement_line(compact[i])]
        text = head + "\n" + "\n".join("- " + x for x in lines)
        old = budget.lengths(block.text)[1] if block else 0
        new_bare, new_delimited = budget.lengths(text)
        if used - old + new_bare <= cap:
            if block is None:
                block = Item("", [], r, t.session_id, chrono[i], True, head=head)
                items.append(block)
                blocks[t.session_id] = block
            block.lines, block.text = lines, text
            block.idx.append(i)
            block.time = min(block.time, chrono[i])
            used += new_delimited - old
    return items


def conflict_pairs(items, owner, texts, vectors, q, tau=.6, tq=.65, limit=2) -> list[tuple[int, int]]:
    """A selected item holding a negated statement relevant to the question, paired with the selected, non-negated item
    that shares at least two content terms with it and is closest in meaning."""
    where = {}
    for k, item in enumerate(items):
        for i in item.idx:
            where.setdefault(i, k)
    negated = [(i, t, np.asarray(v, dtype=float)) for i, t, v in zip(owner, texts, vectors)
               if i in where and NEGATION.search(t) and not t.lower().startswith(("assistant", "the assistant"))]
    if not negated:
        return []
    by_turn = defaultdict(list)
    for i, v in zip(owner, vectors):
        by_turn[i].append(np.asarray(v, dtype=float))
    item_vec = []
    for item in items:
        vs = [v for i in item.idx for v in by_turn.get(i, ())]
        m = np.mean(vs, axis=0) if vs else np.zeros_like(q)
        item_vec.append(m / (np.linalg.norm(m) or 1.0))
    neg_items = {where[i] for i, _, _ in negated}
    pairs, used = [], set()
    for i, text, v in sorted(negated, key=lambda x: -float(x[2] @ q)):
        if float(v @ q) < tq or len(pairs) >= limit:
            break
        k = where[i]
        if k in used:
            continue
        terms = content_terms(text)
        best, bs = None, -1.0
        for m, item in enumerate(items):
            if m == k or m in used or m in neg_items:
                continue
            overlap = len(terms & content_terms(item.text if not item.compact else "\n".join(item.lines)))
            sim = float(item_vec[m] @ v)
            if overlap >= 2 and sim >= tau - .15 and sim + .1 * overlap > bs:
                best, bs = m, sim + .1 * overlap
        if best is not None:
            pairs.append((k, best))
            used.update((k, best))
    return pairs


def outline(nodes, turns, position, chrono, q, cap, budget):
    """One line per session root (its summary), most relevant first within the share, shown in time order."""
    roots = {}
    parents = {child for node in nodes.values() for child in node.children}
    for node in nodes.values():
        if node.id in parents:
            continue
        refs = [position[r] for r in node.source_ids if r in position]
        if refs:
            roots[node.id] = (node, min(refs, key=lambda i: chrono[i]))
    rows = []
    for node, first in roots.values():
        line = " ".join(node.description.summary.split())[:300]
        date = turns[first].timestamp or turns[first].session_id
        rows.append((chrono[first], f"- {date}: {line}", float(np.dot(np.asarray(node.vector, dtype=float), q)),
                     tuple(node.source_ids)))
    used, keep = budget.cost(OUTLINE_HEAD), []
    for row in sorted(rows, key=lambda r: -r[2]):
        c = budget.cost(row[1]) + 1
        if used + c <= cap:
            keep.append(row)
            used += c
    if not keep:
        return None
    keep.sort(key=lambda r: r[0])
    return ("annotation", OUTLINE_HEAD + "\n" + "\n".join(r[1] for r in keep), ())


def organize(items: list[Item], mode: str, facets: Facets | None, q, conflicts, seed: str):
    """Group selected items. Returns (members, header) groups in reading order."""
    taken = {k for pair in conflicts for k in pair}
    cgroups = [(sorted([items[a], items[b]], key=lambda x: x.time), CONFLICT_HEAD) for a, b in conflicts]
    rest = [it for k, it in enumerate(items) if k not in taken]
    if mode == "flat":
        groups = [([it], None) for it in sorted(rest, key=lambda x: x.rank)]
    elif mode == "time":
        groups = [([it], None) for it in sorted(rest, key=lambda x: x.time)]
    else:
        where = {}
        for k, it in enumerate(rest):
            for i in it.idx:
                where.setdefault(i, k)
        owner, labels = {}, []
        if facets is not None:
            scores = facets.vectors @ q
            top = float(scores.max())
            for j in np.argsort(-scores, kind="stable")[:3]:
                if scores[j] < top - .05:
                    break
                ks = sorted({where[i] for i in facets.members[j] if i in where and where[i] not in owner})
                if len({rest[k].session for k in ks}) >= 2:
                    for k in ks:
                        owner[k] = len(labels)
                    labels.append(facets.texts[j])
        groups = [([rest[k] for k in sorted(owner) if owner[k] == g],
                   f"[Related evidence across sessions | relation: {labels[g]} | shown earlier to later; "
                   f"the last one is the most recent]") for g in range(len(labels))]
        by_session = {}
        for k, it in enumerate(rest):
            if k not in owner:
                by_session.setdefault(it.session, []).append(it)
        groups += [(members, None) for members in by_session.values()]
        groups = [(sorted(m, key=lambda x: x.time), h) for m, h in groups]
        groups.sort(key=lambda g: min(m.rank for m in g[0]))
        if mode == "rand":
            rng = np.random.default_rng(int(md5(seed.encode()).hexdigest()[:8], 16))
            pool = [m for g in groups for m in g[0]]
            rng.shuffle(pool)
            shuffled, at = [], 0
            for members, head in groups:
                shuffled.append((sorted(pool[at:at + len(members)], key=lambda x: x.time), head))
                at += len(members)
            groups = shuffled
    if cgroups:
        key = (lambda g: min(m.time for m in g[0])) if mode == "time" else (lambda g: min(m.rank for m in g[0]))
        groups = sorted(cgroups + groups, key=key)
    return groups


def render(groups, pinned, turns, cap, budget: Budget, candidates: int, paths=None,
           expanded: int = 0) -> tuple[SearchResult | None, int]:
    """Render groups after the pinned annotations; annotations cost tokens, so the lowest-ranked item is dropped until
    the exact context fits the budget. Returns the result (None if the annotations alone exceed the budget) and the
    number of dropped items. Whole turns lifted by the graph walk carry their walk path."""
    paths = paths or {}
    dropped = 0
    while True:
        blocks, evidence = [], []
        for kind, text, refs in pinned:
            blocks.append(text)
            evidence.append(Evidence(kind, f"annotation:{len(evidence)}", refs, text, 0.0))
        for members, head in groups:
            if not members:
                continue
            texts = [m.text for m in members]
            if head:
                blocks.append(head + "\n" + "\n\n".join(texts))
                evidence.append(Evidence("annotation", f"group:{len(evidence)}",
                                         tuple(turns[i].id for m in members for i in m.idx), head, 0.0))
            else:
                blocks.extend(texts)
            for m in members:
                if m.compact:
                    evidence.append(Evidence("statements", f"condensed:{m.session}", tuple(turns[i].id for i in m.idx),
                                             m.text, float(-m.rank)))
                else:
                    t = turns[m.idx[0]]
                    evidence.append(Evidence("turn", t.id, (t.id,), t.text, float(-m.rank), paths.get(t.id, ())))
        context = "\n\n".join(blocks)
        size = budget.cost(context) if context else 0
        members = [m for g in groups for m in g[0]]
        if size <= cap or not members:
            if size > cap:
                return None, dropped
            return SearchResult(tuple(evidence), context, size, candidates, expanded), dropped
        worst = max(members, key=lambda x: x.rank)
        groups = [([m for m in g[0] if m is not worst], g[1]) for g in groups]
        dropped += 1
