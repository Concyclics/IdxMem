from dataclasses import replace
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from idxmem import ByteCounter, IdxMem, IndexConfig, ModelResponse, SearchConfig, TokenUsage, Turn
from idxmem.demo import DemoEmbedding
from idxmem.hierarchy import facet_gate, facet_layer
from idxmem.index import FACTS


class StatementWriter:
    """Deterministic leaf writer: one statement per turn (from a lookup, else the turn text), and typed facts from a
    lookup keyed by statement text. Every call reports usage, so tests can count model calls by operation."""
    identity = "test-statement-writer"

    def __init__(self, statements=None, facts=None):
        self.statements = statements or {}
        self.facts = facts or {}

    def complete(self, messages, *, max_tokens, json_mode=False):
        system, text = messages[0]["content"], messages[-1]["content"]
        usage = TokenUsage(10, 5)
        if not json_mode:
            return ModelResponse("answer", usage)
        if system == FACTS:
            rows = []
            for line in text.splitlines():
                number, _, statement = line.partition(". ")
                for subject, relation, obj in self.facts.get(statement, ()):
                    rows.append({"i": int(number), "subject": subject, "relation": relation, "object": obj, "time": ""})
            return ModelResponse(json.dumps({"facts": rows}), usage)
        found = re.findall(r"^\[([^ |\]]+) \| [^\]]*\] [^:]+: (.*)$", text, re.M)
        statements = [{"turn": ref, "text": self.statements.get(ref, body)} for ref, body in found]
        return ModelResponse(json.dumps({"summary": text[:200], "entities": [], "topics": [], "events": [],
                                         "statements": statements}), usage)


class HierarchicalSearchTests(TestCase):
    def setUp(self):
        self.workspace = TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.db = Path(self.workspace.name) / "memory.sqlite3"

    def memory(self, writer, index=None):
        return IdxMem(self.db, embedder=DemoEmbedding(), writer=writer, counter=ByteCounter(),
                      index=index or IndexConfig(scene_turns=2))

    def calls(self, mem):
        return {row["operation"]: row["calls"] for row in mem.token_usage()}

    def test_statement_key_retrieves_a_turn_whose_raw_text_lacks_the_terms(self):
        writer = StatementWriter({"a2": "Caroline adopted a puppy named Biscuit from the shelter."})
        mem = self.memory(writer)
        mem.append([Turn("a1", "s1", "Caroline", "Guess what happened this weekend!", "2026-05-01"),
                    Turn("a2", "s1", "Caroline", "We finally brought him home, he is so tiny.", "2026-05-01"),
                    Turn("b1", "s2", "Melanie", "The pottery class starts on Tuesday.", "2026-05-03"),
                    Turn("b2", "s2", "Melanie", "I painted a sunset over the lake.", "2026-05-03")])
        question = "What is the name of the puppy Caroline adopted?"
        config = SearchConfig(budget=80, compact_max_budget=0)
        mem.refresh_pending()
        result = mem.search(question, config)
        self.assertEqual(result.verbatim_source_ids, ("a2",))
        self.assertLessEqual(result.evidence_tokens, 80)
        self.assertEqual(self.calls(mem), {"extract": 2})

    def test_search_makes_no_model_call_and_respects_every_budget(self):
        writer = StatementWriter()
        mem = self.memory(writer, IndexConfig(scene_turns=2, facts=True))
        mem.append([Turn(f"t{i}", f"s{i % 3}", "user", f"Entry {i} about the garden and the budget plan number {i}.",
                         f"2026-0{1 + i % 3}-01") for i in range(9)])
        mem.refresh_pending()
        before = mem.token_usage()
        for budget in (0, 40, 120, 300, 5000):
            for organize in ("flat", "time", "rel", "rand"):
                config = SearchConfig(budget=budget, organize=organize, facets=True, conflicts=True,
                                      instructions=2, outline=.3)
                result = mem.search("Summarize the garden budget over time", config)
                self.assertLessEqual(result.evidence_tokens, budget)
                self.assertEqual(result.evidence_tokens, ByteCounter().count(result.context))
        self.assertEqual(mem.token_usage(), before)

    def test_compact_statements_fill_small_budgets_grouped_per_session(self):
        writer = StatementWriter({f"t{i}": f"S{i}: the user logged {i} km." for i in range(6)})
        mem = self.memory(writer)
        mem.append([Turn(f"t{i}", "run" if i < 3 else "ride", "user", f"Today I went out and logged {i} km " + "x" * 120)
                    for i in range(6)])
        mem.refresh_pending()
        small = mem.search("How many km did the user log?", SearchConfig(budget=400, compact_max_budget=512))
        large = mem.search("How many km did the user log?", SearchConfig(budget=400, compact_max_budget=256))
        self.assertIn("(condensed)", small.context)
        self.assertTrue(any(e.kind == "statements" for e in small.evidence))
        self.assertTrue(set(small.source_ids) > set(large.source_ids))
        self.assertNotIn("(condensed)", large.context)
        for block in small.context.split("\n\n"):
            if "(condensed)" in block:
                self.assertTrue(all(line.startswith("- [t") for line in block.splitlines()[1:]))

    def test_time_organization_orders_turns_chronologically(self):
        mem = self.memory(StatementWriter())
        mem.append([Turn("late", "s2", "user", "The roof repair finished.", "2026-03-01"),
                    Turn("early", "s1", "user", "The roof started leaking.", "2026-01-01")])
        mem.refresh_pending()
        result = mem.search("roof repair leaking", SearchConfig(budget=500, organize="time"))
        self.assertEqual(result.verbatim_source_ids, ("early", "late"))

    def test_facts_are_written_at_build_time_and_drive_gated_relation_groups(self):
        statements = {"a": "James adopted a dog named Ned.", "b": "James got a cat called Luna.",
                      "c": "Maria booked flights to Lisbon.", "d": "The weather was rainy."}
        facts = {statements["a"]: [("James", "owns_pet", "dog Ned")],
                 statements["b"]: [("James", "owns_pet", "cat Luna")],
                 statements["c"]: [("Maria", "plans_trip", "Lisbon")]}
        writer = StatementWriter(statements, facts)
        mem = self.memory(writer, IndexConfig(scene_turns=1, facts=True, fact_batch=25))
        mem.append([Turn("a", "s1", "James", "Ned is home with us now.", "2026-01-05"),
                    Turn("c", "s1", "Maria", "Tickets are done.", "2026-01-05"),
                    Turn("b", "s2", "James", "And then Luna arrived too.", "2026-02-07"),
                    Turn("d", "s2", "Maria", "It rained all day.", "2026-02-07")])
        mem.refresh_pending()
        self.assertEqual(self.calls(mem), {"aggregate": 2, "extract": 4, "facts": 4})
        nodes, _ = mem.graph()
        tagged = sorted((f.subject, f.relation) for n in nodes for f in n.description.facts)
        self.assertEqual(tagged, [("James", "owns_pet"), ("James", "owns_pet"), ("Maria", "plans_trip")])

        leaves = [n for n in nodes if not n.children]
        position = {t.id: i for i, t in enumerate(mem.turns())}
        embed = lambda texts: mem._vectors(texts, store=False)
        layer = facet_layer(leaves, position, .75, embed)
        q = np.asarray(embed(["What pets does James have?"])[0])
        self.assertTrue(facet_gate(layer, q, "What pets does James have?"))
        self.assertFalse(facet_gate(layer, q, "What pets does the user have?"))

        config = SearchConfig(budget=600, facets=True, organize="rel")
        result = mem.search("What pets does James have?", config)
        head = "[Related evidence across sessions | relation: james owns pet"
        self.assertIn(head, result.context)
        start = result.context.index(head)
        self.assertLess(start, result.context.index("[a |"))
        self.assertLess(result.context.index("[a |"), result.context.index("[b |"))
        self.assertNotIn("Related evidence", mem.search("What pets does James have?", replace(config, facets=False)).context)

    def test_annotations_pin_instructions_pair_conflicts_and_outline_global_questions(self):
        statements = {"i": "The user requests that answers about code include type hints.",
                      "n": "The user has never written Flask routes before.",
                      "p": "The user wrote Flask routes for the login page."}
        mem = self.memory(StatementWriter(statements), IndexConfig(scene_turns=1))
        mem.append([Turn("i", "s1", "user", "Please always add type hints when you show me code.", "2026-01-01"),
                    Turn("n", "s2", "user", "I have zero experience with that framework.", "2026-02-01"),
                    Turn("p", "s3", "user", "Finished the Flask routes for the login page today.", "2026-03-01")])
        mem.refresh_pending()
        config = SearchConfig(budget=2000, instructions=1, conflicts=True, outline=.3)
        result = mem.search("Has the user written Flask routes?", config)
        self.assertTrue(result.context.startswith("[Standing instructions and preferences the user stated earlier]\n"
                                                  "- The user requests that answers about code include type hints."))
        self.assertIn("[Possibly conflicting statements about the same topic | shown earlier to later]", result.context)
        self.assertNotIn("[Outline of related sessions", result.context)
        overall = mem.search("Summarize how the user's Flask work evolved over time", config)
        self.assertIn("[Outline of related sessions in time order (session summaries)]", overall.context)
        self.assertEqual(self.calls(mem), {"extract": 3})

    def test_raw_turns_are_searchable_before_the_first_refresh(self):
        mem = self.memory(StatementWriter())
        mem.append([Turn("x", "s", "user", "The ferry leaves at noon."), Turn("y", "s", "user", "Lunch was pasta.")])
        result = mem.search("When does the ferry leave?", SearchConfig(budget=60))
        self.assertEqual(result.verbatim_source_ids, ("x",))
        self.assertEqual(mem.token_usage(), [])

    def test_defaults_are_the_frozen_configuration(self):
        c = SearchConfig()
        self.assertEqual(
            (c.strategy, c.scene_weight, c.session_weight, c.lexical_weight, c.statement_weight, c.length_cost,
             c.facets, c.facet_weight, c.facet_theta, c.facet_gate, c.compact_share, c.compact_max_budget,
             c.organize, c.conflicts, c.instructions, c.outline, c.refill),
            ("hierarchical", .35, .1, .1, .5, 3.0, True, .5, .75, True, .5, 2048, "rel", False, 3, .3, True))
        self.assertFalse(IndexConfig().facts)

    def test_refill_pays_for_annotations_before_selection(self):
        statements = {"i": "The user requests that answers about the garden cite the season."}
        mem = self.memory(StatementWriter(statements), IndexConfig(scene_turns=2))
        mem.append([Turn("i", "s0", "user", "Always tell me the season when we talk about the garden.", "2026-01-01")]
                   + [Turn(f"t{i}", f"s{1 + i % 4}", "user", f"Garden log {i}: " + "planted rows of beans " * (1 + i % 5),
                           f"2026-0{2 + i % 4}-01") for i in range(16)])
        mem.refresh_pending()
        unused = {True: 0, False: 0}
        for budget in range(150, 1200, 50):
            for refill in (True, False):
                result = mem.search("How did the garden evolve over time?", SearchConfig(budget=budget, refill=refill))
                self.assertLessEqual(result.evidence_tokens, budget)
                self.assertEqual(result.evidence_tokens, ByteCounter().count(result.context))
                self.assertTrue(result.context.startswith("[Standing instructions"))
                unused[refill] += budget - result.evidence_tokens
        self.assertLess(unused[True], unused[False])

    def test_an_index_without_facts_searches_as_the_no_facet_variant(self):
        mem = self.memory(StatementWriter(), IndexConfig(scene_turns=1))
        mem.append([Turn(f"t{i}", f"s{i % 2}", "James", f"James walked the dog on day {i}.", f"2026-01-0{i + 1}")
                    for i in range(6)])
        mem.refresh_pending()
        for budget in (60, 400):
            on = mem.search("Where did James walk the dog?", SearchConfig(budget=budget))
            off = mem.search("Where did James walk the dog?", SearchConfig(budget=budget, facets=False))
            self.assertEqual(on.context, off.context)
