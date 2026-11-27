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


@dataclass(frozen=True, slots=True)
class Event:
    description: str
    start: date
    end: date

    def __post_init__(self) -> None:
        if not self.description.strip() or self.end < self.start:
            raise ValueError("An event requires a description and an ordered interval")


@dataclass(frozen=True, slots=True)
class Description:
    summary: str
    entities: tuple[str, ...] = ()
    topics: tuple[str, ...] = ()
    events: tuple[Event, ...] = ()


@dataclass(frozen=True, slots=True)
class Node:
    id: str
    session_id: str
    level: int
    description: Description
    source_ids: tuple[str, ...]
    children: tuple[str, ...]
    vector: tuple[float, ...]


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

    def __post_init__(self) -> None:
        integer_options = (self.scene_turns, self.scene_tokens, self.fan_in, self.summary_tokens,
                           self.workers, self.edge_beam, self.links_per_type, self.temporal_days)
        if any(type(n) is not int or n < 1 for n in integer_options) or self.fan_in < 2:
            raise ValueError("Index limits must be positive integers and fan-in must be at least two")
        if not 0 <= self.semantic_threshold <= 1:
            raise ValueError("Semantic threshold must be between zero and one")


@dataclass(frozen=True, slots=True)
class SearchConfig:
    budget: int = 2048
    seed_k: int = 32
    hops: int = 2
    max_nodes: int = 64
    max_candidates: int = 96
    neighbors_per_type: int = 4
    graph_weight: float = 0.25
    protected_seeds: int = 2
    summaries: bool = False
    relations: tuple[Relation, ...] = RELATIONS

    def __post_init__(self) -> None:
        limits = (self.seed_k, self.max_nodes, self.max_candidates, self.neighbors_per_type)
        nonnegative = (self.budget, self.hops, self.protected_seeds)
        if any(type(n) is not int or n < 1 for n in limits):
            raise ValueError("Search limits must be positive integers")
        if any(type(n) is not int or n < 0 for n in nonnegative):
            raise ValueError("Budget, hops and protected seeds must be nonnegative integers")
        if not 0 <= self.graph_weight <= 1:
            raise ValueError("Graph weight must be between zero and one")
        if len(set(self.relations)) != len(self.relations) or set(self.relations) - set(RELATIONS):
            raise ValueError("Relation types must be distinct, supported values")


@dataclass(frozen=True, slots=True)
class Evidence:
    kind: Literal["turn", "summary"]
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
