"""Command-line interface and a format-neutral evidence evaluation runner."""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from statistics import mean
import sys
import time

from .demo import example
from .graph import GraphBackendError
from .memory import IdxMem
from .neo4j import Neo4jGraphStore
from .providers import ByteCounter, HuggingFaceCounter, OpenAIChat, OpenAIEmbedding, OpenAIEndpoint
from .types import IndexConfig, SearchConfig, Turn


def json_lines(path: Path):
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number} requires a JSON object")
                yield row


def dump(value, *, file=sys.stdout):
    print(json.dumps(value, ensure_ascii=False, default=str), file=file, flush=True)


def configure(args) -> tuple[IdxMem, SearchConfig]:
    options = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    index = IndexConfig(**options.get("index", {}))
    search_options = dict(options.get("search", {}))
    if "relations" in search_options:
        search_options["relations"] = tuple(search_options["relations"])
    search = SearchConfig(**search_options)
    if getattr(args, "budget", None) is not None:
        search = replace(search, budget=args.budget)
    if getattr(args, "raw_only", False):
        search = replace(search, strategy="graph", hops=0)

    base = os.environ.get("IDXMEM_API_BASE_URL", "http://127.0.0.1:8000/v1")
    key = os.environ.get("IDXMEM_API_KEY")
    embed = OpenAIEmbedding(
        OpenAIEndpoint(os.environ.get("IDXMEM_EMBED_BASE_URL", base),
                       api_key=os.environ.get("IDXMEM_EMBED_API_KEY", key)),
        os.environ.get("IDXMEM_EMBED_MODEL", "BAAI/bge-m3"),
        identity=os.environ.get("IDXMEM_EMBED_IDENTITY"),
    )
    writer_model = os.environ.get("IDXMEM_WRITER_MODEL", "Qwen3.8-27B-FP8")
    writer = OpenAIChat(OpenAIEndpoint(base, api_key=key), writer_model,
                        identity=os.environ.get("IDXMEM_WRITER_IDENTITY"), options=options.get("writer_options"))
    reader = OpenAIChat(OpenAIEndpoint(os.environ.get("IDXMEM_READER_BASE_URL", base),
                                      api_key=os.environ.get("IDXMEM_READER_API_KEY", key)),
                        os.environ.get("IDXMEM_READER_MODEL", writer_model), options=options.get("reader_options"))
    tokenizer = os.environ.get("IDXMEM_TOKENIZER")
    counter = HuggingFaceCounter(tokenizer) if tokenizer else ByteCounter()
    neo4j_uri = os.environ.get("IDXMEM_NEO4J_URI")
    graph = (Neo4jGraphStore(neo4j_uri, username=os.environ.get("IDXMEM_NEO4J_USER", "neo4j"),
                            password=os.environ.get("IDXMEM_NEO4J_PASSWORD"),
                            database=os.environ.get("IDXMEM_NEO4J_DATABASE", "neo4j")) if neo4j_uri else None)
    try:
        return IdxMem(args.db, embedder=embed, writer=writer, reader=reader, counter=counter,
                      index=index, graph_store=graph), search
    except Exception:
        if graph is not None:
            graph.close()
        raise


def sync_when_configured(memory: IdxMem) -> None:
    if memory.graph_store is not None:
        try:
            memory.sync_graph()
        except GraphBackendError as error:
            print(f"idxmem: {error}", file=sys.stderr)


def build(memory: IdxMem, args) -> None:
    if args.watch:
        if args.interval <= 0 or args.session:
            raise ValueError("A watch requires a positive interval and processes all pending sessions")
        while True:
            for session in memory.pending_sessions():
                try:
                    dump(asdict(memory.refresh(session)))
                except (RuntimeError, ValueError) as error:
                    dump({"session_id": session, "error": str(error)}, file=sys.stderr)
            sync_when_configured(memory)
            time.sleep(args.interval)
    else:
        results = [memory.refresh(args.session)] if args.session else memory.refresh_pending()
        sync_when_configured(memory)
        dump([asdict(result) for result in results])


def evaluate(memory: IdxMem, settings: SearchConfig, args) -> dict:
    questions = list(json_lines(args.questions))
    ids = set()
    for item in questions:
        uid = item.get("id")
        gold = item.get("evidence", [])
        if (not isinstance(uid, str) or not uid or uid in ids or not isinstance(item.get("question"), str)
                or not item["question"].strip() or not isinstance(gold, list)
                or any(not isinstance(ref, str) or not ref for ref in gold)):
            raise ValueError("Evaluation rows require unique string IDs, questions and optional evidence ID arrays")
        ids.add(uid)
    cells = []
    for budget in args.budgets or [settings.budget]:
        config = replace(settings, budget=budget)
        rows = []
        for item in questions:
            then = time.perf_counter()
            answer = memory.ask(item["question"], config, max_tokens=args.max_answer_tokens) if args.answer else None
            result = answer.retrieval if answer is not None else memory.search(item["question"], config)
            elapsed = time.perf_counter() - then
            gold = set(item.get("evidence", ()))
            found = set(result.verbatim_source_ids)
            rows.append({
                "id": item["id"], "verbatim_source_ids": result.verbatim_source_ids,
                "evidence_tokens": result.evidence_tokens, "candidate_count": result.candidates,
                "expanded_nodes": result.expanded_nodes, "elapsed_seconds": elapsed,
                "recall": len(gold & found) / len(gold) if gold else None,
                "complete_evidence": gold <= found if gold else None,
                "answer": answer.text if answer is not None else None,
                "query_llm_tokens": (answer.usage.total_tokens if answer.usage else None) if answer else 0,
            })
        eligible = [r for r in rows if r["recall"] is not None]
        metered = [r["query_llm_tokens"] for r in rows if r["query_llm_tokens"] is not None]
        cells.append({"budget": budget, "questions": len(rows), "eligible_questions": len(eligible),
                      "mean_recall": mean(r["recall"] for r in eligible) if eligible else None,
                      "complete_evidence_rate": mean(r["complete_evidence"] for r in eligible) if eligible else None,
                      "mean_evidence_tokens": mean(r["evidence_tokens"] for r in rows) if rows else None,
                      "mean_query_llm_tokens": mean(metered) if metered else None,
                      "unmetered_queries": len(rows) - len(metered), "rows": rows})
    return {"token_counter": memory.counter.identity, "cells": cells, "llm_usage": memory.token_usage()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Persistent, budgeted conversation memory")
    parser.add_argument("--db", type=Path, default=Path("idxmem.sqlite3"))
    parser.add_argument("--config", type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    ingest = commands.add_parser("ingest", help="Append turns from JSON Lines")
    ingest.add_argument("turns", type=Path)
    worker = commands.add_parser("build", help="Refresh the secondary graph")
    worker.add_argument("--session")
    worker.add_argument("--watch", action="store_true")
    worker.add_argument("--interval", type=float, default=2.0)
    for action in ("search", "ask", "evaluate"):
        sub = commands.add_parser(action)
        sub.add_argument("--budget", type=int)
        sub.add_argument("--raw-only", action="store_true")
        if action == "evaluate":
            sub.add_argument("questions", type=Path)
            sub.add_argument("--budgets", nargs="+", type=int)
            sub.add_argument("--answer", action="store_true")
        else:
            sub.add_argument("question")
        if action != "search":
            sub.add_argument("--max-answer-tokens", type=int, default=512)
    commands.add_parser("status")
    commands.add_parser("graph")
    commands.add_parser("sync-graph", help="Publish the committed index to the configured graph backend")
    commands.add_parser("demo")
    args = parser.parse_args(argv)
    memory = None
    try:
        if args.action == "demo":
            dump(example())
            return 0
        memory, settings = configure(args)
        if args.action == "ingest":
            dump(asdict(memory.append(Turn(**row) for row in json_lines(args.turns))))
        elif args.action == "build":
            build(memory, args)
        elif args.action == "search":
            dump(asdict(memory.search(args.question, settings)))
        elif args.action == "ask":
            dump(asdict(memory.ask(args.question, settings, max_tokens=args.max_answer_tokens)))
        elif args.action == "evaluate":
            dump(evaluate(memory, settings, args))
        elif args.action == "status":
            dump({**memory.status(), "llm_usage": memory.token_usage()})
        elif args.action == "sync-graph":
            dump(asdict(memory.sync_graph()))
        else:
            nodes, edges = memory.graph()
            dump({"nodes": [{k: v for k, v in asdict(node).items() if k not in ("vector", "statement_vectors")}
                            for node in nodes],
                  "edges": [asdict(edge) for edge in edges]})
    except KeyboardInterrupt:
        return 130
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as error:
        print(f"idxmem: {error}", file=sys.stderr)
        return 1
    finally:
        if memory is not None and isinstance(memory.graph_store, Neo4jGraphStore):
            memory.graph_store.close()
    return 0
