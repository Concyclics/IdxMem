"""A small, deterministic example that runs without downloading models."""

from hashlib import blake2b
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

from .index import terms
from .memory import IdxMem
from .providers import ByteCounter
from .types import IndexConfig, ModelResponse, SearchConfig, Turn


class DemoEmbedding:
    identity = "idxmem-demo-hash-256"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        result = []
        for text in texts:
            vector = [0.0] * 256
            for token in terms(text):
                key = int.from_bytes(blake2b(token.encode(), digest_size=4).digest())
                vector[key % 256] += 1 if (key >> 8) & 1 else -1
            result.append(vector)
        return result


class DemoWriter:
    identity = "idxmem-demo-description"

    def complete(self, messages: Sequence[dict[str, str]], *, max_tokens: int,
                 json_mode: bool = False) -> ModelResponse:
        text = messages[-1]["content"]
        if not json_mode:
            return ModelResponse("Review the returned verbatim turns and their source IDs.")
        entities = ["Project Atlas"] if "project atlas" in text.casefold() else []
        return ModelResponse(json.dumps({"summary": text[:250], "entities": entities, "topics": [], "events": []}))


def example() -> dict:
    with TemporaryDirectory(prefix="idxmem-demo-") as home:
        memory = IdxMem(Path(home) / "conversation.sqlite3", embedder=DemoEmbedding(),
                        writer=DemoWriter(), counter=ByteCounter(), index=IndexConfig(scene_turns=2))
        memory.append([
            Turn("t1", "may", "user", "Project Atlas has a strict shellfish allergy constraint.", "2026-05-01"),
            Turn("t2", "june", "user", "I want to book a Kyoto dinner venue for Project Atlas.", "2026-06-02"),
        ])
        question = "Booking a Kyoto dinner venue for Project Atlas?"
        config = SearchConfig(strategy="graph", budget=350, seed_k=1)
        before = memory.search(question, config)
        memory.refresh_pending()
        after = memory.search(question, config)
        return {"before_indexing": before.context, "after_indexing": after.context,
                "verbatim_source_ids": after.verbatim_source_ids, "status": memory.status()}
