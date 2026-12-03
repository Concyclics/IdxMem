"""SQLite transactions for the immutable log and published index snapshots."""

from contextlib import contextmanager
from dataclasses import asdict
from datetime import date
import json
from pathlib import Path
import sqlite3
from typing import Iterable, Iterator, Mapping, Sequence
from uuid import uuid4

from .graph import GraphBackendError, GraphDelta, GraphVersion
from .types import Description, Edge, Event, Fact, Node, Statement, TokenUsage, Turn


SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, revision INTEGER NOT NULL DEFAULT 0,
    indexed_revision INTEGER NOT NULL DEFAULT 0, root TEXT
);
CREATE TABLE IF NOT EXISTS turns (
    sequence INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL REFERENCES sessions(id), speaker TEXT NOT NULL,
    text TEXT NOT NULL, timestamp TEXT, vector TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_session ON turns(session_id, sequence);
CREATE TRIGGER IF NOT EXISTS immutable_turn_update BEFORE UPDATE ON turns
BEGIN SELECT RAISE(ABORT, 'turns are immutable'); END;
CREATE TRIGGER IF NOT EXISTS immutable_turn_delete BEFORE DELETE ON turns
BEGIN SELECT RAISE(ABORT, 'turns are immutable'); END;
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
    level INTEGER NOT NULL, description TEXT NOT NULL, source_ids TEXT NOT NULL,
    children TEXT NOT NULL, vector TEXT NOT NULL, statement_vectors TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS nodes_session ON nodes(session_id);
CREATE TABLE IF NOT EXISTS edges (
    source TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    target TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    relation TEXT NOT NULL, weight REAL NOT NULL, reason TEXT NOT NULL,
    PRIMARY KEY(source, target, relation)
);
CREATE INDEX IF NOT EXISTS edges_target ON edges(target);
CREATE TABLE IF NOT EXISTS graph_publications (
    sequence INTEGER PRIMARY KEY, stamp TEXT NOT NULL,
    changed_nodes TEXT NOT NULL, edge_sources TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS text_vectors (
    model TEXT NOT NULL, text TEXT NOT NULL, vector TEXT NOT NULL, PRIMARY KEY(model, text)
);
CREATE TABLE IF NOT EXISTS usage (
    sequence INTEGER PRIMARY KEY, operation TEXT NOT NULL, model TEXT NOT NULL,
    input_tokens INTEGER, output_tokens INTEGER, cached_input_tokens INTEGER
);
"""


def wire(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str, sort_keys=True)


def load_turn(row: sqlite3.Row) -> Turn:
    return Turn(row["id"], row["session_id"], row["speaker"], row["text"], row["timestamp"])


def load_node(row: sqlite3.Row | Mapping) -> Node:
    data = json.loads(row["description"])
    events = tuple(Event(e["description"], date.fromisoformat(e["start"]), date.fromisoformat(e["end"]))
                   for e in data["events"])
    statements = tuple(Statement(s["turn_id"], s["text"]) for s in data.get("statements", ()))
    facts = tuple(Fact(f["statement"], f["subject"], f["relation"], f["object"], f.get("time", ""))
                  for f in data.get("facts", ()))
    description = Description(data["summary"], tuple(data["entities"]), tuple(data["topics"]), events,
                              statements, facts)
    keys = row.keys() if hasattr(row, "keys") else ()
    extra = json.loads(row["statement_vectors"]) if "statement_vectors" in keys else []
    return Node(row["id"], row["session_id"], row["level"], description, tuple(json.loads(row["source_ids"])),
                tuple(json.loads(row["children"])), tuple(json.loads(row["vector"])), tuple(map(tuple, extra)))


class Store:
    def __init__(self, path: str | Path, index_identity: dict):
        if str(path) == ":memory:":
            raise ValueError("IdxMem requires a SQLite file for independent reader and writer connections")
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
        with self.transaction(write=True) as db:
            key = wire(index_identity)
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('index_identity', ?)", (key,))
            stored = db.execute("SELECT value FROM metadata WHERE key='index_identity'").fetchone()[0]
            if stored != key:
                raise ValueError("Index settings, writer, embedding model or tokenizer differ from this database")
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('graph_bank', ?)", (uuid4().hex,))
            db.execute("INSERT OR IGNORE INTO graph_publications VALUES (0, ?, '[]', '[]')", (uuid4().hex,))
            self.graph_bank = db.execute("SELECT value FROM metadata WHERE key='graph_bank'").fetchone()[0]

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, isolation_level=None, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            yield db
        finally:
            db.close()

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    @staticmethod
    def check_dimensions(db: sqlite3.Connection, dimension: int, *, initialize: bool = False) -> None:
        if initialize:
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('dimensions', ?)", (str(dimension),))
        value = db.execute("SELECT value FROM metadata WHERE key='dimensions'").fetchone()
        if value is not None and int(value[0]) != dimension:
            raise ValueError("Embedding dimension differs from the turn index")

    @staticmethod
    def nodes(db: sqlite3.Connection, session_id: str | None = None) -> dict[str, Node]:
        rows = (db.execute("SELECT * FROM nodes ORDER BY id") if session_id is None else
                db.execute("SELECT * FROM nodes WHERE session_id=? ORDER BY id", (session_id,)))
        return {row["id"]: load_node(row) for row in rows}

    @staticmethod
    def save_nodes(db: sqlite3.Connection, nodes: Iterable[Node]) -> None:
        db.executemany(
            "INSERT INTO nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ((n.id, n.session_id, n.level, wire(asdict(n.description)), wire(n.source_ids),
              wire(n.children), wire(n.vector), wire(n.statement_vectors)) for n in nodes),
        )

    @staticmethod
    def save_edges(db: sqlite3.Connection, edges: Iterable[Edge]) -> None:
        db.executemany("INSERT INTO edges VALUES (?, ?, ?, ?, ?)",
                       ((e.source, e.target, e.relation, e.weight, e.reason) for e in edges))

    @staticmethod
    def edges(db: sqlite3.Connection, limit: int, sources: set[str] | None = None) -> list[Edge]:
        if sources == set():
            return []
        filters = ("", "")
        params = (limit,)
        if sources is not None:
            filters = ("WHERE source IN (SELECT value FROM json_each(?))",
                       "WHERE target IN (SELECT value FROM json_each(?))")
            selected = wire(sorted(sources))
            params = (selected, selected, limit)
        rows = db.execute(f"""
            WITH directions AS (
                SELECT source, target, relation, weight, reason FROM edges
                {filters[0]}
                UNION ALL
                SELECT target, source, relation, weight, reason FROM edges
                {filters[1]}
            ), ranked AS (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY source, relation ORDER BY weight DESC, target
                ) AS position FROM directions
            )
            SELECT source, target, relation, weight, reason FROM ranked
            WHERE position<=? ORDER BY source,relation,position
        """, params)
        return [Edge(*row) for row in rows]

    @staticmethod
    def graph_version(db: sqlite3.Connection) -> GraphVersion:
        row = db.execute("SELECT sequence,stamp FROM graph_publications ORDER BY sequence DESC LIMIT 1").fetchone()
        return GraphVersion(*row)

    @staticmethod
    def edge_sources(db: sqlite3.Connection, session_id: str) -> set[str]:
        rows = db.execute("""
            SELECT e.source, e.target FROM nodes n JOIN edges e ON e.source=n.id WHERE n.session_id=?
            UNION ALL
            SELECT e.source, e.target FROM nodes n JOIN edges e ON e.target=n.id WHERE n.session_id=?
        """, (session_id, session_id))
        return {uid for row in rows for uid in row}

    @staticmethod
    def publish_graph(db: sqlite3.Connection, changed_nodes: set[str], edge_sources: set[str]) -> None:
        db.execute("INSERT INTO graph_publications(stamp,changed_nodes,edge_sources) VALUES (?,?,?)",
                   (uuid4().hex, wire(sorted(changed_nodes)), wire(sorted(edge_sources))))

    def graph_delta(self, previous: GraphVersion | None, edge_limit: int) -> tuple[GraphVersion, GraphDelta]:
        with self.transaction() as db:
            current = self.graph_version(db)
            if previous is None:
                nodes = self.nodes(db)
                edges = self.edges(db, edge_limit)
                return current, GraphDelta(tuple(nodes.values()), (), tuple(nodes), tuple(edges))
            stamp = db.execute("SELECT stamp FROM graph_publications WHERE sequence=?", (previous.sequence,)).fetchone()
            if stamp is None or stamp[0] != previous.stamp:
                raise GraphBackendError("The remote graph belongs to a different history of this SQLite database")
            if previous == current:
                return current, GraphDelta((), (), (), ())
            diffs = db.execute("SELECT changed_nodes,edge_sources FROM graph_publications WHERE sequence>? "
                               "ORDER BY sequence", (previous.sequence,))
            changed, sources = set(), set()
            for row in diffs:
                changed.update(json.loads(row["changed_nodes"]))
                sources.update(json.loads(row["edge_sources"]))
            rows = db.execute("SELECT * FROM nodes WHERE id IN (SELECT value FROM json_each(?)) ORDER BY id",
                              (wire(sorted(changed)),))
            nodes = {row["id"]: load_node(row) for row in rows}
            edges = self.edges(db, edge_limit, sources)
            return current, GraphDelta(tuple(nodes.values()), tuple(sorted(changed - nodes.keys())),
                                       tuple(sorted(sources)), tuple(edges))

    @staticmethod
    def text_vectors(db: sqlite3.Connection, model: str, texts: Iterable[str]) -> dict[str, tuple[float, ...]]:
        rows = db.execute("SELECT text, vector FROM text_vectors WHERE model=? AND text IN "
                          "(SELECT value FROM json_each(?))", (model, wire(sorted(set(texts)))))
        return {row["text"]: tuple(json.loads(row["vector"])) for row in rows}

    @staticmethod
    def save_text_vectors(db: sqlite3.Connection, model: str, vectors: Mapping[str, Sequence[float]]) -> None:
        db.executemany("INSERT OR IGNORE INTO text_vectors VALUES (?, ?, ?)",
                       ((model, text, wire(list(v))) for text, v in vectors.items()))

    def record_usage(self, operation: str, model: str, usage: TokenUsage | None) -> None:
        counts = ((usage.input_tokens, usage.output_tokens, usage.cached_input_tokens)
                  if usage else (None, None, None))
        with self.transaction(write=True) as db:
            db.execute("INSERT INTO usage(operation,model,input_tokens,output_tokens,cached_input_tokens) "
                       "VALUES (?,?,?,?,?)", (operation, model, *counts))

    def usage(self) -> list[dict]:
        with self.transaction() as db:
            return [dict(row) for row in db.execute("""
                SELECT operation, model, COUNT(*) AS calls, COUNT(*) - COUNT(input_tokens) AS unmetered_calls,
                    SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens,
                    SUM(cached_input_tokens) AS cached_input_tokens,
                    SUM(input_tokens + output_tokens) AS total_tokens
                FROM usage GROUP BY operation, model ORDER BY operation, model
            """)]
