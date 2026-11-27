"""Optional Neo4j projection of a committed IdxMem graph."""

from dataclasses import asdict
from typing import Callable, Sequence, TypeVar

from .graph import GraphBackendError, GraphDelta, GraphVersion, GraphView, Neighbors, hierarchy_neighbors
from .index import parse_description
from .storage import wire
from .types import Edge, Node, Relation


T = TypeVar("T")

CONSTRAINTS = (
    "CREATE CONSTRAINT idxmem_bank IF NOT EXISTS FOR (n:IdxMemBank) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT idxmem_node IF NOT EXISTS FOR (n:IdxMemNode) REQUIRE (n.bank,n.id) IS UNIQUE",
    "CREATE CONSTRAINT idxmem_turn_ref IF NOT EXISTS FOR (n:IdxMemTurnRef) REQUIRE (n.bank,n.id) IS UNIQUE",
)

VERSION = "MATCH (b:IdxMemBank {id:$bank}) RETURN b.sequence AS sequence, b.stamp AS stamp"


def _version(record) -> GraphVersion | None:
    if record is None or record["sequence"] is None:
        return None
    return GraphVersion(record["sequence"], record["stamp"])


def _node(properties: dict) -> Node:
    return Node(properties["id"], properties["session_id"], properties["level"],
                parse_description(properties["description"]), tuple(properties["source_ids"]),
                tuple(properties["children"]), ())


class _Neo4jView:
    def __init__(self, transaction, bank: str):
        self.transaction = transaction
        self.bank = bank

    def seeds(self, turn_ids: Sequence[str]) -> dict[str, Node]:
        result = self.transaction.run("""
            UNWIND $ids AS id
            MATCH (ref:IdxMemTurnRef {bank:$bank,id:id})-[:IDXMEM_IN_SCENE]->(scene:IdxMemNode)
            RETURN ref.id AS ref, properties(scene) AS scene
        """, bank=self.bank, ids=list(turn_ids))
        nodes = {}
        for row in result:
            if row["ref"] in nodes:
                raise GraphBackendError("The remote graph has multiple scenes for one source turn")
            nodes[row["ref"]] = _node(row["scene"])
        return nodes

    def neighbors(self, node: Node, relations: Sequence[Relation]) -> Neighbors:
        result = self.transaction.run("""
            MATCH (origin:IdxMemNode {bank:$bank,id:$id})
            CALL {
                WITH origin
                MATCH (origin)-[:IDXMEM_CHILD]->(other:IdxMemNode)
                RETURN other, 'child' AS kind, 0.0 AS weight, '' AS reason
                UNION ALL
                WITH origin
                MATCH (origin)<-[:IDXMEM_CHILD]-(other:IdxMemNode)
                RETURN other, 'parent' AS kind, 0.0 AS weight, '' AS reason
                UNION ALL
                WITH origin
                MATCH (origin)-[edge:IDXMEM_REL]->(other:IdxMemNode)
                WHERE edge.kind IN $relations
                RETURN other, edge.kind AS kind, edge.weight AS weight, edge.reason AS reason
            }
            RETURN properties(other) AS node, kind, weight, reason
        """, bank=self.bank, id=node.id, relations=list(relations))
        children, parents, linked = {}, [], []
        for row in result:
            target = _node(row["node"])
            kind = row["kind"]
            if kind == "child":
                children[target.id] = target
            elif kind == "parent":
                parents.append(target)
            else:
                linked.append((Edge(node.id, target.id, kind, row["weight"], row["reason"]), target))
        if set(children) != set(node.children) or len(parents) > 1:
            raise GraphBackendError("The remote graph has inconsistent hierarchy links")
        hierarchy = hierarchy_neighbors(node, [children[uid] for uid in node.children], next(iter(parents), None))
        return [*hierarchy, *linked]


class Neo4jGraphStore:
    def __init__(self, uri: str, *, username: str = "neo4j", password: str | None = None,
                 database: str = "neo4j", timeout: float = 3.0):
        try:
            from neo4j import GraphDatabase
            from neo4j.exceptions import DriverError, Neo4jError
        except ImportError as error:
            raise RuntimeError("Install idxmem[neo4j] to use the Neo4j graph backend") from error
        self._errors = (DriverError, Neo4jError, OSError)
        self._driver = GraphDatabase.driver(uri, auth=(username, password) if password is not None else None,
                                            connection_timeout=timeout, connection_acquisition_timeout=timeout,
                                            max_transaction_retry_time=0)
        self._database = database
        self._initialized = False

    def __enter__(self) -> "Neo4jGraphStore":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        self._driver.close()

    def version(self, bank: str) -> GraphVersion | None:
        try:
            with self._driver.session(database=self._database) as session:
                # The publisher needs the write server's head for its compare-and-swap.
                return _version(session.run(VERSION, bank=bank).single())
        except self._errors as error:
            raise GraphBackendError(f"Neo4j version read failed ({type(error).__name__})") from None

    def read(self, bank: str, version: GraphVersion, search: Callable[[GraphView], T]) -> T:
        def run(transaction):
            if _version(transaction.run(VERSION, bank=bank).single()) != version:
                raise GraphBackendError("Neo4j has a different published graph revision")
            result = search(_Neo4jView(transaction, bank))
            if _version(transaction.run(VERSION, bank=bank).single()) != version:
                raise GraphBackendError("The Neo4j graph changed during the read")
            return result

        try:
            with self._driver.session(database=self._database) as session:
                return session.execute_read(run)
        except self._errors as error:
            raise GraphBackendError(f"Neo4j graph read failed ({type(error).__name__})") from None

    def publish(self, bank: str, previous: GraphVersion | None, version: GraphVersion, delta: GraphDelta) -> None:
        try:
            with self._driver.session(database=self._database) as session:
                if not self._initialized:
                    for constraint in CONSTRAINTS:
                        session.run(constraint).consume()
                    self._initialized = True
                session.execute_write(self._publish, bank, previous, version, delta)
        except self._errors as error:
            raise GraphBackendError(f"Neo4j graph publication failed ({type(error).__name__})") from None

    @staticmethod
    def _write_links(transaction, statement: str, bank: str, rows: list[dict]) -> None:
        receipt = transaction.run(statement, bank=bank, rows=rows).single()
        if receipt is None or receipt["written"] != len(rows):
            raise GraphBackendError("Neo4j could not resolve all graph link endpoints")

    @classmethod
    def _publish(cls, transaction, bank: str, previous: GraphVersion | None, version: GraphVersion,
                 delta: GraphDelta) -> None:
        current = _version(transaction.run("""
            MERGE (b:IdxMemBank {id:$bank})
            SET b.lock = coalesce(b.lock,0) + 1
            RETURN b.sequence AS sequence, b.stamp AS stamp
        """, bank=bank).single())
        if current == version:
            return
        if current != previous:
            raise GraphBackendError("Neo4j publication raced with another worker; retry the sync")
        transaction.run("""
            UNWIND $ids AS id
            MATCH (n:IdxMemNode {bank:$bank,id:id})
            DETACH DELETE n
        """, bank=bank, ids=list(delta.removed)).consume()
        nodes = [dict(id=n.id, session_id=n.session_id, level=n.level, summary=n.description.summary,
                      entities=list(n.description.entities), topics=list(n.description.topics),
                      description=wire(asdict(n.description)), source_ids=list(n.source_ids), children=list(n.children))
                 for n in delta.nodes]
        transaction.run("""
            UNWIND $nodes AS props
            MERGE (n:IdxMemNode {bank:$bank,id:props.id})
            SET n += props
        """, bank=bank, nodes=nodes).consume()
        ids = [node.id for node in delta.nodes]
        transaction.run("""
            UNWIND $ids AS id
            MATCH (n:IdxMemNode {bank:$bank,id:id})-[link:IDXMEM_CHILD]->()
            DELETE link
        """, bank=bank, ids=ids).consume()
        transaction.run("""
            UNWIND $ids AS id
            MATCH (n:IdxMemNode {bank:$bank,id:id})<-[link:IDXMEM_IN_SCENE]-()
            DELETE link
        """, bank=bank, ids=ids).consume()
        cls._write_links(transaction, """
            UNWIND $rows AS row
            MATCH (parent:IdxMemNode {bank:$bank,id:row.source}), (child:IdxMemNode {bank:$bank,id:row.target})
            MERGE (parent)-[:IDXMEM_CHILD]->(child)
            RETURN count(*) AS written
        """, bank, [dict(source=n.id, target=ref) for n in delta.nodes for ref in n.children])
        cls._write_links(transaction, """
            UNWIND $rows AS row
            MATCH (scene:IdxMemNode {bank:$bank,id:row.target})
            MERGE (ref:IdxMemTurnRef {bank:$bank,id:row.source})
            MERGE (ref)-[:IDXMEM_IN_SCENE]->(scene)
            RETURN count(*) AS written
        """, bank, [dict(source=ref, target=n.id) for n in delta.nodes if not n.children for ref in n.source_ids])
        transaction.run("""
            UNWIND $ids AS id
            MATCH (:IdxMemNode {bank:$bank,id:id})-[link:IDXMEM_REL]->()
            DELETE link
        """, bank=bank, ids=list(delta.edge_sources)).consume()
        cls._write_links(transaction, """
            UNWIND $rows AS row
            MATCH (a:IdxMemNode {bank:$bank,id:row.source}), (b:IdxMemNode {bank:$bank,id:row.target})
            MERGE (a)-[link:IDXMEM_REL {kind:row.relation}]->(b)
            SET link.weight = row.weight, link.reason = row.reason
            RETURN count(*) AS written
        """, bank, [asdict(edge) for edge in delta.edges])
        transaction.run("""
            MATCH (b:IdxMemBank {id:$bank})
            SET b.sequence=$sequence, b.stamp=$stamp
        """, bank=bank, sequence=version.sequence, stamp=version.stamp).consume()
