import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from idxmem import ByteCounter, GraphBackendError, IdxMem, IndexConfig, Neo4jGraphStore, SearchConfig, Turn
from idxmem.demo import DemoEmbedding, DemoWriter


QUESTION = "Booking a Kyoto dinner venue for Project Atlas?"
SEARCH = SearchConfig(strategy="graph", budget=1600, seed_k=1, hops=3, relations=("entity",))
TURNS = [
    Turn("older", "may", "user", "Project Atlas has a strict shellfish allergy constraint."),
    Turn("newer", "june", "user", "I want to book a Kyoto dinner venue for Project Atlas."),
]


@skipUnless(os.environ.get("IDXMEM_TEST_NEO4J_URI"), "requires a disposable Neo4j database")
class Neo4jTests(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.home = Path(work.name)

    def memory(self, graph_store=None, database="memory"):
        return IdxMem(self.home / f"{database}.sqlite3", embedder=DemoEmbedding(), writer=DemoWriter(),
                      counter=ByteCounter(), index=IndexConfig(scene_turns=2, fan_in=2), graph_store=graph_store)

    def test_incremental_projection_matches_sqlite(self):
        with Neo4jGraphStore(
            os.environ["IDXMEM_TEST_NEO4J_URI"],
            username=os.environ.get("IDXMEM_TEST_NEO4J_USER", "neo4j"),
            password=os.environ.get("IDXMEM_TEST_NEO4J_PASSWORD"),
            database=os.environ.get("IDXMEM_TEST_NEO4J_DATABASE", "neo4j"),
        ) as backend:
            local, remote = self.memory(), self.memory(backend)
            local.append(TURNS)
            local.refresh_pending()
            expected = local.search(QUESTION, SEARCH)
            self.assertEqual(expected.verbatim_source_ids, ("newer", "older"))
            first = remote.sync_graph()
            self.assertEqual(remote.sync_graph(), first)
            with patch.object(remote.store, "nodes", side_effect=AssertionError("used SQLite fallback")):
                self.assertEqual(remote.search(QUESTION, SEARCH), expected)

            local.append([Turn("t3", "june", "user", "Project Atlas reserved the Kyoto restaurant.")])
            local.refresh_pending()
            local.append([Turn("t4", "june", "assistant", "Project Atlas confirmed the table for Friday.")])
            local.refresh_pending()
            expected = local.search(QUESTION, SEARCH)
            self.assertEqual(remote.status()["graph_projection"]["state"], "pending")
            self.assertEqual(remote.search(QUESTION, SEARCH), expected)
            self.assertEqual(remote.sync_graph().sequence, first.sequence + 2)
            self.assertEqual(remote.status()["graph_projection"]["state"], "current")
            with patch.object(remote.store, "nodes", side_effect=AssertionError("used SQLite fallback")):
                self.assertEqual(remote.search(QUESTION, SEARCH), expected)

            other = self.memory(backend, database="independent")
            other.append([TURNS[1]])
            other.refresh_pending()
            other.sync_graph()
            with patch.object(other.store, "nodes", side_effect=AssertionError("used SQLite fallback")):
                self.assertEqual(other.search(QUESTION, SEARCH).verbatim_source_ids, ("newer",))
            self.assertEqual(remote.search(QUESTION, SEARCH), expected)

    def test_unavailable_backend_preserves_append_and_query(self):
        with socket.socket() as unavailable:
            unavailable.bind(("127.0.0.1", 0))
            port = unavailable.getsockname()[1]
            with Neo4jGraphStore(f"bolt://127.0.0.1:{port}", timeout=0.2) as backend:
                local, remote = self.memory(), self.memory(backend)
                remote.append(TURNS)
                self.assertEqual(remote.search(QUESTION, SEARCH).verbatim_source_ids, ("newer",))
                remote.refresh_pending()
                self.assertEqual(remote.search(QUESTION, SEARCH), local.search(QUESTION, SEARCH))
                self.assertEqual(remote.status()["graph_projection"]["state"], "unavailable")
                with self.assertRaises(GraphBackendError):
                    remote.sync_graph()
