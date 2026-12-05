# IdxMem

IdxMem is a conversation memory system with an immutable turn log and a hierarchical index. Raw turns become searchable on append. A worker extracts scene descriptions with one statement per turn, updates bounded-fan-in session trees, optionally tags typed facts, and builds typed links across sessions. Retrieval ranks raw turns with keys from every level of the hierarchy under a fixed evidence budget and makes no model call before answering.

## Quick start

Python 3.11 or newer is required. NumPy is installed with the core package and is used for batched link scoring.

```bash
python -m pip install .
idxmem demo
```

The offline demo retrieves the latest Project Atlas turn before indexing. After the index refresh, an entity link also retrieves the earlier turn with the allergy constraint. The demo uses deterministic test providers.

## Run with model endpoints

Start an OpenAI-compatible chat endpoint with JSON-mode support and an embedding endpoint. Set the environment variables for the endpoints and your tokenizer.

```bash
python -m pip install '.[tokenizer]'
export IDXMEM_API_BASE_URL=http://127.0.0.1:8000/v1
export IDXMEM_EMBED_BASE_URL=http://127.0.0.1:8001/v1
export IDXMEM_WRITER_MODEL=Qwen3.8-27B-FP8
export IDXMEM_EMBED_MODEL=BAAI/bge-m3
export IDXMEM_TOKENIZER=/path/to/tokenizer.json
```

Use `IDXMEM_API_KEY` when the chat endpoint requires authentication. `IDXMEM_EMBED_API_KEY` and `IDXMEM_READER_API_KEY` can override it. `IDXMEM_READER_MODEL` and `IDXMEM_READER_BASE_URL` let you change the reader while reusing a built index. Pin provider revisions through `IDXMEM_EMBED_IDENTITY` and `IDXMEM_WRITER_IDENTITY` if a served alias can change underneath a deployment.

```bash
idxmem --db atlas.sqlite3 --config examples/vllm-qwen.json ingest examples/atlas.turns.jsonl
idxmem --db atlas.sqlite3 --config examples/vllm-qwen.json build
idxmem --db atlas.sqlite3 --config examples/vllm-qwen.json ask \
  --budget 1024 'What should I consider when booking the Project Atlas dinner?'
```

`build --watch` runs index maintenance in its own process. You can append and search with the same database while the worker is running. `status` reports graph freshness, published revisions, and model token usage. `graph` exports the active nodes, typed links, and source pointers as JSON.

## Optional Neo4j graph backend

SQLite is the default backend and the source of truth for raw turns, embeddings, and committed graph revisions. Neo4j serves a secondary index of summary nodes, hierarchy links, typed cross-session links, and turn IDs. The application continues to run candidate ranking, graph expansion limits, and evidence packing with the same rules on both backends.

Install the optional driver and connect to a Neo4j 5.26 or later server. Supply the password through `IDXMEM_NEO4J_PASSWORD`. The publishing account needs permission to create uniqueness constraints on its first sync and to write the projection.

```bash
python -m pip install '.[neo4j,tokenizer]'
export IDXMEM_NEO4J_URI=bolt://127.0.0.1:7687
export IDXMEM_NEO4J_USER=neo4j
export IDXMEM_NEO4J_DATABASE=neo4j

idxmem --db atlas.sqlite3 --config examples/vllm-qwen.json sync-graph
idxmem --db atlas.sqlite3 --config examples/vllm-qwen.json status
```

Use the same model and index configuration that created the SQLite bank. The first sync projects its entire committed graph. Subsequent syncs publish changed nodes and affected links from SQLite's revision journal, which is retained for catch-up. `build` and `build --watch` sync automatically after local maintenance. With the Python API, pass a `Neo4jGraphStore` as `graph_store` to `IdxMem`, call `memory.sync_graph()` after refreshing, and close the backend when finished. Custom graph backends can implement the `GraphStore` protocol.

Queries use Neo4j when its published revision matches the SQLite snapshot. On connection failure or revision mismatch, they read the same graph directly from SQLite. New raw turns remain searchable immediately on append. `status` reports the local and remote revisions and the projection state. Separate SQLite banks share one Neo4j database safely. If you copy a SQLite file to create a divergent bank, use a separate Neo4j database for the copy.

## Python API

```python
from idxmem import (
    HuggingFaceCounter, IdxMem, OpenAIChat, OpenAIEmbedding, OpenAIEndpoint,
    SearchConfig, Turn,
)

chat = OpenAIEndpoint("http://127.0.0.1:8000/v1")
embedding = OpenAIEndpoint("http://127.0.0.1:8001/v1")
memory = IdxMem(
    "research.sqlite3",
    embedder=OpenAIEmbedding(embedding, "BAAI/bge-m3"),
    writer=OpenAIChat(chat, "Qwen3.8-27B-FP8"),
    counter=HuggingFaceCounter("/path/to/tokenizer.json"),
)

memory.append([Turn("t1", "session-1", "user", "The workshop moved to Friday.")])
print(memory.search("When is the workshop?").verbatim_source_ids)
memory.refresh_pending()
answer = memory.ask("When is the workshop?", SearchConfig(budget=1024))
print(answer.text, answer.retrieval.verbatim_source_ids, answer.usage)
```

Implement the `EmbeddingModel`, `LanguageModel`, and `TokenCounter` protocols to use other providers. The writer is called concurrently during scene processing. A custom writer should support concurrent calls or use one worker in `IndexConfig`.

## Index and evidence

- **Append-only base layer.** SQLite commits each batch of turns and vectors atomically. Replaying a batch with identical IDs and content is idempotent. A conflicting use of an existing ID fails the append.
- **Incremental hierarchy.** The index groups complete turns into contiguous scenes. Scene extraction and each aggregation layer can run concurrently. Unchanged subtrees keep their IDs and are reused. A worker publishes a new tree only if its source revision is still current.
- **Typed links.** Entity overlap, scene similarity, and event-interval proximity use deterministic rules. Each session pair has its own top-down beam. The linker scores vectors in batches, reuses node features across peer sessions, and materializes edges for the selected pairs. Each node exposes a bounded number of outgoing links per relation type. Updating one session refreshes its incident links.
- **Per-turn statements and typed facts.** Each leaf scene description also carries one self-contained statement per turn, embedded at build time. With `IndexConfig(facts=True)`, the writer also tags each leaf's statements with typed facts (subject, relation, object, time) in calls of up to 25 statements. The relation names and facet keys are embedded when the session is published, so queries only read them.
- **Hierarchical-key retrieval (default).** `SearchConfig(strategy="hierarchical")` scores every raw turn by fusing z-scored channels. These are the turn embedding, its leaf-scene summary, its session's best turn, BM25, and its own build-time statement, minus a length cost relative to the budget. On an index built with typed facts, the facet layer groups facts that share a subject and a relation cluster across sessions. It adds a question-to-facet channel only when the question names the subject of its closest facet. At budgets up to `compact_max_budget`, turns ranked below the raw share are given as their statements, grouped per session. The selected evidence can be organized by rank, time, or relation group. It can carry pinned annotations: standing user instructions, possibly conflicting statements, and a session outline for questions about order or overall progress. Search makes no model call. See "Frozen configuration" below.
- **Graph expansion.** `strategy="graph"` adjusts the hierarchical ranking along the index's graph rather than replacing it. The walk starts at the leaf scenes of the top `seed_k` turns of the hierarchical ranking and follows hierarchy and typed links, with hop, node, and per-type neighbor limits. A reached turn gains `graph_weight` (default 1, chosen on development data) times its walk strength, but never more than the score of the seed whose scene started the walk, and the walk never lowers a score. Nothing is evicted: every turn keeps a place in the order, which is then selected, organized, and packed as in hierarchical search. With `graph_weight=0` the result equals hierarchical search. Whole turns lifted by the walk carry their traversal path. `strategy="dense"` (`--raw-only` in the CLI) packs whole raw turns in cosine order: the flat dense retrieval baseline.
- **Token accounting.** The evidence budget includes rendered headers and separators. Model usage records provider-reported input, output, and cached input tokens separately from that evidence count. Embedding calls and unknown LLM usage are outside the measured LLM total. `ask` makes one answering call.

The bundled SQLite implementation uses exact dense search and local graph snapshots. Its runtime and storage costs depend on corpus size. Without a tokenizer file, the CLI budget uses UTF-8 bytes as a reproducible offline unit.

## Frozen configuration

The `SearchConfig()` and `IndexConfig()` defaults are IdxMem v2, frozen on development data on 2026-12-05 before any v2 test run. One configuration serves every benchmark; only the compact-statement rule depends on the budget.

| Setting | Value |
|---|---|
| Channel weights (turn, scene, session, BM25, statement) | 1, 0.35, 0.1, 0.1, 0.5 |
| Length cost | 3 × turn tokens / budget |
| Compact statements | lower-ranked turns beyond a 50% raw share, budgets ≤ 2,048 |
| Organization | session groups in time order, groups in rank order |
| Annotations | up to 3 standing user instructions; a session outline (30% of the budget) for questions about order or overall progress |
| Packing (`refill=True`) | annotations are paid for before selection; the selection budget is the largest one, to 8 tokens, at which nothing has to be dropped, so the leftover budget is refilled |
| Typed facts | off (`IndexConfig(facts=False)`): the writer makes no fact-tagging calls and search uses no facet channel |

Earlier variants, frozen on 2026-12-03, remain available as switches:

- **Final-noF.** `SearchConfig(refill=False)` on the default index. Selection uses the whole budget, and the lowest-ranked items are dropped until the annotations fit, which can leave budget unused.
- **Final-F.** Build with `IndexConfig(facts=True)` (or `"index": {"facts": true}` in a CLI config) and search with `SearchConfig(refill=False)`. The writer tags typed facts (one call per 25 statements); search adds the gated facet channel (weight 0.5, relation clusters at cosine 0.75, used when the question names the subject of its closest facet) and groups related evidence across sessions. `SearchConfig(facets=False)` searches such an index without the facet layer.

## Evaluation and reproduction

Use one database per memory bank. Input turns are JSON Lines with `id`, `session_id`, `speaker`, `text`, and optional `timestamp`. Evaluation questions use `id`, `question`, and an optional `evidence` array of gold turn IDs.

```bash
idxmem --db atlas.sqlite3 --config examples/vllm-qwen.json evaluate \
  examples/atlas.questions.jsonl --budgets 1024 1856 4096 8960 --answer > atlas-results.json
```

The runner exports per-question verbatim sources, evidence Recall, complete coverage, latency, answer text, and actual query LLM tokens when available. Gold IDs are used only for evaluation. Re-run with `--raw-only` for the flat-search control. Apply the benchmark's official scorer to the exported answers for accuracy or rubric scores.

`examples/vllm-qwen.json` records the model options for a Qwen/BGE setup and builds the default v2 index (no typed facts); search uses the frozen defaults. The archived benchmark scores used additional dataset adapters and reader/packing settings. To report scores from this standalone package, rerun and record the dataset split, provider revisions, tokenizer, index settings, evidence budgets, and judge.

## Development

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

To include the Neo4j integration tests, install `.[neo4j]` and set `IDXMEM_TEST_NEO4J_URI` and `IDXMEM_TEST_NEO4J_PASSWORD` for a disposable database. The optional `IDXMEM_TEST_NEO4J_USER` and `IDXMEM_TEST_NEO4J_DATABASE` both default to `neo4j`.

Licensed under the [MIT License](LICENSE).
