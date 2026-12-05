"""Public data types and provider interfaces."""

from dataclasses import dataclass
from datetime import date
from typing import Literal, Protocol, Sequence


Relation = Literal["entity", "semantic", "temporal"]
RELATIONS: tuple[Relation, ...] = ("entity", "semantic", "temporal")


@dataclass(frozen=True, slots=True)
class Turn:
    id: str
    session_id: str
    speaker: str
    text: str
    timestamp: str | None = None

    def __post_init__(self) -> None:
        for value in (self.id, self.session_id, self.speaker, self.text):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Turn ID, session ID, speaker and text must be nonempty strings")
        if self.timestamp is not None and not isinstance(self.timestamp, str):
            raise ValueError("Turn timestamp must be an ISO date or datetime string")

    def render(self) -> str:
        time = f" | {self.timestamp}" if self.timestamp else ""
        return f"[{self.id} | {self.session_id}{time}] {self.speaker}: {self.text}"

    def session_header(self) -> str:
        """Header of a condensed block that gives this turn's session as build-time statements."""
        time = f" | {self.timestamp}" if self.timestamp else ""
        return f"[{self.session_id}{time}]"

    def statement_line(self, statements: Sequence[str]) -> str:
        """One line of a condensed block: this turn's build-time statements."""
        return f"[{self.id}] " + " ".join(statements)


@dataclass(frozen=True, slots=True)
class Event:
    description: str
    start: date
    end: date

    def __post_init__(self) -> None:
        if not self.description.strip() or self.end < self.start:
            raise ValueError("An event requires a description and an ordered interval")


@dataclass(frozen=True, slots=True)
class Statement:
    """One build-time statement about one raw turn, written by the leaf writer (a compact, self-contained claim)."""
    turn_id: str
    text: str


@dataclass(frozen=True, slots=True)
class Fact:
    """A typed fact (subject | relation | object | time) tagged from one leaf statement at build time."""
    statement: int
    subject: str
    relation: str
    object: str
    time: str = ""


@dataclass(frozen=True, slots=True)
class Description:
    summary: str
    entities: tuple[str, ...] = ()
    topics: tuple[str, ...] = ()
    events: tuple[Event, ...] = ()
    statements: tuple[Statement, ...] = ()
    facts: tuple[Fact, ...] = ()


@dataclass(frozen=True, slots=True)
class Node:
    id: str
    session_id: str
    level: int
    description: Description
    source_ids: tuple[str, ...]
    children: tuple[str, ...]
    vector: tuple[float, ...]
    statement_vectors: tuple[tuple[float, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class Edge:
    source: str
    target: str
    relation: Relation | Literal["hierarchy"]
    weight: float
    reason: str


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0

    def __post_init__(self) -> None:
        values = (self.input_tokens, self.output_tokens, self.cached_input_tokens)
        if any(type(value) is not int or value < 0 for value in values):
            raise ValueError("Token counters must be nonnegative integers")
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError("Cached tokens cannot exceed input tokens")

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class ModelResponse:
    text: str
    usage: TokenUsage | None = None


class EmbeddingModel(Protocol):
    identity: str

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


class LanguageModel(Protocol):
    identity: str

    def complete(
        self, messages: Sequence[dict[str, str]], *, max_tokens: int, json_mode: bool = False
    ) -> ModelResponse: ...


class TokenCounter(Protocol):
    identity: str

    def count(self, text: str) -> int: ...


@dataclass(frozen=True, slots=True)
class IndexConfig:
    scene_turns: int = 8
    scene_tokens: int = 2048
    fan_in: int = 10
    summary_tokens: int = 384
    workers: int = 4
    edge_beam: int = 12
    links_per_type: int = 8
    semantic_threshold: float = 0.68
    temporal_days: int = 30
    statement_tokens: int = 96
    facts: bool = False
    fact_batch: int = 25
    fact_tokens: int = 4096

    def __post_init__(self) -> None:
        integer_options = (self.scene_turns, self.scene_tokens, self.fan_in, self.summary_tokens,
                           self.workers, self.edge_beam, self.links_per_type, self.temporal_days,
                           self.statement_tokens, self.fact_batch, self.fact_tokens)
        if any(type(n) is not int or n < 1 for n in integer_options) or self.fan_in < 2:
            raise ValueError("Index limits must be positive integers and fan-in must be at least two")
        if not 0 <= self.semantic_threshold <= 1:
            raise ValueError("Semantic threshold must be between zero and one")


Strategy = Literal["hierarchical", "graph", "dense"]
Organization = Literal["flat", "time", "rel", "rand"]


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Query-time settings. The defaults are the frozen IdxMem v2 configuration (dev-selected; v2 frozen 2026-12-05):
    hierarchical-key retrieval, compact statements up to 2,048 budget tokens, session-grouped evidence, three pinned
    standing instructions and a session outline (30% of the budget) for questions about order or overall progress, with
    the pinned annotations paid for before selection so the leftover budget is refilled (`refill`). The gated facet
    channel is used only when the index stores typed facts (IndexConfig(facts=True), off by default). It makes no LLM
    call. Channel weights apply to z-scored channels. "graph" adjusts the hierarchical ranking along a bounded walk over
    hierarchy and typed links from its top `seed_k` turns (a reached turn gains `graph_weight` times the walk strength,
    never above its seed; nothing is evicted; `graph_weight` 0 equals "hierarchical"). "dense" packs whole raw turns in
    cosine order (the flat baseline)."""
    budget: int = 2048
    strategy: Strategy = "hierarchical"
    scene_weight: float = 0.35
    session_weight: float = 0.1
    lexical_weight: float = 0.1
    statement_weight: float = 0.5
    length_cost: float = 3.0
    facets: bool = True
    facet_weight: float = 0.5
    facet_theta: float = 0.75
    facet_gate: bool = True
    compact_share: float = 0.5
    compact_max_budget: int = 2048
    organize: Organization = "rel"
    conflicts: bool = False
    instructions: int = 3
    outline: float = 0.3
    refill: bool = True
    seed_k: int = 32
    hops: int = 2
    max_nodes: int = 64
    neighbors_per_type: int = 4
    graph_weight: float = 1.0
    relations: tuple[Relation, ...] = RELATIONS

    def __post_init__(self) -> None:
        limits = (self.seed_k, self.max_nodes, self.neighbors_per_type)
        nonnegative = (self.budget, self.hops)
        if any(type(n) is not int or n < 1 for n in limits):
            raise ValueError("Search limits must be positive integers")
        if any(type(n) is not int or n < 0 for n in nonnegative):
            raise ValueError("Budget and hops must be nonnegative integers")
        if not 0 <= self.graph_weight < float("inf"):
            raise ValueError("Graph weight must be a nonnegative number")
        if len(set(self.relations)) != len(self.relations) or set(self.relations) - set(RELATIONS):
            raise ValueError("Relation types must be distinct, supported values")
        if self.strategy not in ("hierarchical", "graph", "dense") or self.organize not in ("flat", "time", "rel", "rand"):
            raise ValueError("Unknown search strategy or evidence organization")
        if not 0 < self.compact_share <= 1 or not 0 <= self.outline < 1 or not 0 <= self.facet_theta <= 1:
            raise ValueError("Compact share must be in (0, 1]; outline share and facet threshold in [0, 1)")
        if type(self.instructions) is not int or self.instructions < 0 or self.compact_max_budget < 0:
            raise ValueError("Instruction count and compact budget limit must be nonnegative integers")
        if type(self.refill) is not bool:
            raise ValueError("Refill must be a boolean")


@dataclass(frozen=True, slots=True)
class Evidence:
    kind: Literal["turn", "summary", "statements", "annotation"]
    id: str
    source_ids: tuple[str, ...]
    text: str
    score: float
    path: tuple[Edge, ...] = ()


@dataclass(frozen=True, slots=True)
class SearchResult:
    evidence: tuple[Evidence, ...]
    context: str
    evidence_tokens: int
    candidates: int
    expanded_nodes: int

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(ref for item in self.evidence for ref in item.source_ids))

    @property
    def verbatim_source_ids(self) -> tuple[str, ...]:
        return tuple(item.id for item in self.evidence if item.kind == "turn")


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    retrieval: SearchResult
    usage: TokenUsage | None


@dataclass(frozen=True, slots=True)
class AppendResult:
    inserted: int
    existing: int


@dataclass(frozen=True, slots=True)
class RefreshResult:
    session_id: str
    revision: int
    published: bool
    generated_nodes: int = 0
    reused_nodes: int = 0
    reason: str | None = None
