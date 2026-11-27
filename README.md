# IdxMem

IdxMem is a conversation memory system with an immutable turn log and a hierarchical graph index. It implements the paper's Link-on-Write design. Raw turns become searchable on append. A worker extracts scene descriptions, updates bounded-fan-in session trees, and builds typed links across sessions. Retrieval starts with raw-turn embeddings and expands through the graph under a fixed evidence budget.

## Quick start

Python 3.11 or newer is required. The core package uses only the Python standard library.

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
- **Typed links.** Entity overlap, scene similarity, and event-interval proximity use deterministic rules. Candidate pairs are ranked during top-down matching. Each node exposes a bounded number of outgoing links per relation type. Updating one session refreshes its incident links.
- **Budgeted retrieval.** Dense search seeds the graph. Hop, node, neighbor, and candidate limits bound expansion. The packer keeps whole original turns, protects top raw seeds, and can append cited summaries when they fit. Evidence items expose source IDs and traversal paths. `--raw-only` gives a flat dense retrieval baseline.
- **Token accounting.** The evidence budget includes rendered headers and separators. Model usage records provider-reported input, output, and cached input tokens separately from that evidence count. Embedding calls and unknown LLM usage are outside the measured LLM total. `ask` makes one answering call.

The bundled SQLite implementation uses exact dense search and local graph snapshots. Its runtime and storage costs depend on corpus size. Without a tokenizer file, the CLI budget uses UTF-8 bytes as a reproducible offline unit.

## Evaluation and reproduction

Use one database per memory bank. Input turns are JSON Lines with `id`, `session_id`, `speaker`, `text`, and optional `timestamp`. Evaluation questions use `id`, `question`, and an optional `evidence` array of gold turn IDs.

```bash
idxmem --db atlas.sqlite3 --config examples/vllm-qwen.json evaluate \
  examples/atlas.questions.jsonl --budgets 1024 1856 4096 8960 --answer > atlas-results.json
```

The runner exports per-question verbatim sources, evidence Recall, complete coverage, latency, answer text, and actual query LLM tokens when available. Gold IDs are used only for evaluation. Re-run with `--raw-only` for the flat-search control. Apply the benchmark's official scorer to the exported answers for accuracy or rubric scores.

`examples/vllm-qwen.json` records the model options and core traversal parameters for a Qwen/BGE experiment. The archived benchmark scores used additional dataset adapters and reader/packing settings. To report scores from this standalone package, rerun and record the dataset split, provider revisions, tokenizer, index settings, evidence budgets, and judge.

## Development

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Licensed under the [MIT License](LICENSE).
