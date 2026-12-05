from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase

from idxmem import ByteCounter, IdxMem, IndexConfig, ModelResponse, SearchConfig, TokenUsage, Turn
from idxmem.demo import DemoEmbedding, DemoWriter
from idxmem.index import link_sessions, relation_candidates
from idxmem.types import Description, Edge, Node


class Writer(DemoWriter):
    def complete(self, messages, *, max_tokens, json_mode=False):
        reply = super().complete(messages, max_tokens=max_tokens, json_mode=json_mode)
        return replace(reply, usage=TokenUsage(21, 9, 2))


class LinkingTests(TestCase):
    def test_beam_keeps_exact_threshold_and_tie_order_across_batches(self):
        threshold = 2.0 ** -55
        left_vector = (.5, .5, .5)
        right_vector = (1.0, 2.0 ** -54, -1.0)
        description = Description("Scene")
        children = [Node(uid, "left", 0, description, (), (), left_vector) for uid in ("z", "a")]
        peers = [Node(f"peer-{i:03}", "right", 0, description, (), (), right_vector)
                 for i in reversed(range(66))]
        left = Node("left", "left", 1, description, (), tuple(n.id for n in children), (0.,) * 3)
        right = Node("right", "right", 1, description, (), tuple(n.id for n in peers), (0.,) * 3)
        nodes = {n.id: n for n in [left, right, *children, *peers]}

        config = IndexConfig(edge_beam=1, semantic_threshold=threshold)
        expected = [Edge("a", "peer-000", "semantic", threshold, "Similar scene descriptions")]

        self.assertEqual(relation_candidates(children[1], peers[-1], config), (threshold, expected))
        self.assertEqual(link_sessions(left, right, nodes, config), expected)


class MemoryTests(TestCase):
    def setUp(self):
        self.workspace = TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.db = Path(self.workspace.name) / "memory.sqlite3"
        self.writer = Writer()

    def memory(self, config=None):
        return IdxMem(self.db, embedder=DemoEmbedding(), writer=self.writer, counter=ByteCounter(), index=config)

    def test_raw_turns_are_searchable_before_indexing_and_survive_reopen(self):
        first = Turn("a", "s", "user", "The boat leaves at noon.")
        mem = self.memory()
        self.assertEqual(mem.append([first]).inserted, 1)
        self.assertEqual(mem.pending_sessions(), ("s",))
        self.assertEqual(mem.search("boat").verbatim_source_ids, ("a",))
        self.assertEqual(mem.token_usage(), [])
        self.assertEqual(mem.append([first]).existing, 1)
        with self.assertRaises(ValueError):
            mem.append([Turn("b", "s", "user", "Second"), replace(first, text="Changed")])
        self.assertEqual(self.memory().turns(), (first,))
        self.assertEqual(self.memory().status()["pending_sessions"], 1)
        with sqlite3.connect(self.db) as connection, self.assertRaises(sqlite3.IntegrityError):
            connection.execute("UPDATE turns SET text='changed' WHERE id='a'")

    def test_recursive_append_reuses_existing_subtrees(self):
        config = IndexConfig(scene_turns=1, fan_in=2)
        mem = self.memory(config)
        turns = [Turn(str(i), "s", "user", f"Entry {i}") for i in range(5)]
        mem.append(turns[:4])
        first, = mem.refresh_pending()
        old_nodes = {n.id for n in mem.graph()[0]}
        self.assertEqual(first.generated_nodes, 7)
        mem.append(turns[4:])
        second = mem.refresh("s")
        nodes, _ = mem.graph()
        root = next(n for n in nodes if n.id == mem.status()["sessions"][0]["root"])
        self.assertEqual(second.generated_nodes, 2)
        self.assertEqual(second.reused_nodes, 7)
        self.assertLessEqual(max(len(n.children) for n in nodes), 2)
        self.assertEqual(root.source_ids, ("0", "1", "2", "3", "4"))
        self.assertTrue(old_nodes <= {n.id for n in nodes})
        self.assertEqual(mem.refresh("s").reason, "current")
        self.assertEqual(sum(row["total_tokens"] for row in mem.token_usage()), 9 * 30)

    def test_graph_evidence_budget_and_one_answer_call(self):
        mem = self.memory(IndexConfig(scene_turns=1))
        mem.append([
            Turn("older", "may", "user", "Project Atlas has a strict shellfish allergy constraint."),
            Turn("newer", "june", "user", "I want to book a Kyoto dinner venue for Project Atlas."),
        ])
        question = "Booking a Kyoto dinner venue for Project Atlas?"
        cfg = SearchConfig(strategy="graph", seed_k=1, budget=240, hops=1, relations=("entity",), max_candidates=2)
        before = mem.search(question, cfg)
        self.assertEqual(before.verbatim_source_ids, ("newer", "older"))   # dense order refills the budget
        self.assertEqual((before.candidates, before.evidence[-1].path), (1, ()))
        mem.refresh_pending()
        result = mem.search(question, cfg)
        self.assertEqual(result.verbatim_source_ids, ("newer", "older"))
        self.assertEqual(result.evidence[-1].path[0].relation, "entity")
        self.assertLessEqual(result.evidence[-1].score, result.evidence[0].score)
        flat = mem.search(question, replace(cfg, hops=0))
        self.assertEqual((flat.candidates, flat.evidence[-1].path), (1, ()))
        self.assertLessEqual(mem.search(question, replace(cfg, budget=85)).evidence_tokens, 85)
        self.assertEqual(mem.search(question, replace(cfg, budget=0)).context, "")
        self.assertEqual(mem.ask(question, cfg).usage.total_tokens, 30)
        usage = {row["operation"]: row for row in mem.token_usage()}
        self.assertEqual(usage["answer"]["calls"], 1)
        self.assertEqual(usage["extract"]["calls"], 2)
        self.assertEqual(result.candidates, 2)

    def test_graph_walk_keeps_every_seed_and_ranks_walk_turns_at_or_below_their_seed(self):
        from math import cos, sin
        from idxmem.graph import LocalGraph
        from idxmem.retrieval import search

        angle = {"s1": .9, "s2": .8, "w1": .7, "w2": .6, "w3": .5}
        records = [(Turn(uid, "s", "user", f"turn {uid}"), (c, (1 - c * c) ** .5)) for uid, c in angle.items()]
        leaves = {"L1": Node("L1", "s", 1, Description("scene one"), ("s1", "w1", "w2", "w3"), (), (1.0, 0.0)),
                  "L2": Node("L2", "s", 1, Description("scene two"), ("s2",), (), (1.0, 0.0))}
        graph = LocalGraph(leaves, [])
        cfg = SearchConfig(strategy="graph", seed_k=2, max_candidates=3, hops=1, protected_seeds=1, budget=5000)
        result = search("q", (1.0, 0.0), records, graph, cfg, ByteCounter())
        self.assertEqual(result.verbatim_source_ids, ("s1", "w1", "s2", "w2", "w3"))
        score = {e.id: e.score for e in result.evidence}
        self.assertAlmostEqual(score["w1"], score["s1"])        # .7 + .25 * .95 capped at its seed's .9
        self.assertEqual(result.candidates, 3)                   # both seeds plus one walk turn
        self.assertTrue(result.evidence[1].path and not result.evidence[3].path)
        none = search("q", (1.0, 0.0), records, graph, replace(cfg, max_candidates=2), ByteCounter())
        self.assertEqual((none.candidates, none.verbatim_source_ids), (2, ("s1", "s2", "w1", "w2", "w3")))

    def test_concurrent_append_does_not_publish_an_old_refresh(self):
        entered, release = Event(), Event()

        class BlockingWriter(Writer):
            def complete(self, messages, *, max_tokens, json_mode=False):
                entered.set()
                if not release.wait(timeout=10):
                    raise TimeoutError("test did not release the writer")
                return super().complete(messages, max_tokens=max_tokens, json_mode=json_mode)

        self.writer = BlockingWriter()
        mem = self.memory()
        mem.append([Turn("a", "s", "user", "first")])
        with ThreadPoolExecutor(max_workers=1) as pool:
            refresh = pool.submit(mem.refresh, "s")
            try:
                self.assertTrue(entered.wait(timeout=5))
                mem.append([Turn("b", "s", "user", "new raw evidence")])
                self.assertIn("b", mem.search("new raw evidence").verbatim_source_ids)
            finally:
                release.set()
            self.assertEqual(refresh.result(timeout=5).reason, "superseded")
        self.assertEqual(mem.status()["nodes"], 0)
        self.assertTrue(mem.refresh("s").published)
        self.assertEqual(mem.graph()[0][0].source_ids, ("a", "b"))

    def test_invalid_summary_preserves_raw_log_and_receipt(self):
        class InvalidWriter(Writer):
            def complete(self, *args, **kwargs):
                return ModelResponse("not JSON", TokenUsage(20, 4))

        self.writer = InvalidWriter()
        mem = self.memory()
        mem.append([Turn("a", "s", "user", "saved evidence")])
        with self.assertRaises(ValueError):
            mem.refresh("s")
        self.assertEqual(mem.pending_sessions(), ("s",))
        self.assertEqual(mem.search("saved evidence").verbatim_source_ids, ("a",))
        self.assertEqual(mem.token_usage()[0]["total_tokens"], 24)

    def test_temporal_links_use_intervals_and_ranked_degree_limits(self):
        class IntervalWriter(Writer):
            def complete(self, messages, *, max_tokens, json_mode=False):
                text = messages[-1]["content"]
                when = text.split(" | ")[2].split("]")[0]
                return ModelResponse(json.dumps({
                    "summary": text,
                    "events": [{"description": "scheduled event", "start": when, "end": when}],
                }))

        self.writer = IntervalWriter()
        mem = self.memory(IndexConfig(temporal_days=10, links_per_type=1))
        mem.append([Turn("a", "a", "user", "first", "2026-06-01"),
                    Turn("b", "b", "user", "second", "2026-06-02"),
                    Turn("c", "c", "user", "third", "2026-06-10"),
                    Turn("d", "d", "user", "fourth", "2026-07-01")])
        mem.refresh_pending()
        nodes, edges = mem.graph()
        by_id = {node.id: node.session_id for node in nodes}
        temporal = [(by_id[edge.source], by_id[edge.target]) for edge in edges if edge.relation == "temporal"]
        self.assertCountEqual(temporal, [("a", "b"), ("b", "a"), ("c", "b")])
