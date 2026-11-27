"""Reference providers for OpenAI-compatible endpoints and tokenizers."""

from hashlib import sha256
import json
from pathlib import Path
from typing import Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .types import ModelResponse, TokenUsage


class OpenAIEndpoint:
    def __init__(self, base_url: str, *, api_key: str | None = None, timeout: float = 120):
        parsed = urlsplit(base_url)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username
                or parsed.password or parsed.query or parsed.fragment):
            raise ValueError("Use an HTTP(S) API URL without credentials, query or fragment")
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.timeout = timeout

    def post(self, resource: str, payload: dict) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(f"{self.base_url}/{resource}", body, headers)
        if self._api_key:
            request.add_unredirected_header("Authorization", f"Bearer {self._api_key}")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except HTTPError as error:
            error.close()
            raise RuntimeError(f"Model endpoint rejected {resource} with HTTP {error.code}") from None
        except (OSError, URLError, ValueError):
            raise RuntimeError(f"Model endpoint failed to return JSON for {resource}") from None
        if not isinstance(data, dict):
            raise ValueError(f"Model endpoint returned a non-object response for {resource}")
        return data


class OpenAIEmbedding:
    def __init__(self, endpoint: OpenAIEndpoint, model: str, *, identity: str | None = None):
        self.endpoint = endpoint
        self.model = model
        self.identity = identity or model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        data = self.endpoint.post("embeddings", {"model": self.model, "input": list(texts),
                                                  "encoding_format": "float"})
        rows = sorted(data["data"], key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(texts))):
            raise ValueError("Embedding response indices do not match the request")
        return [row["embedding"] for row in rows]


class OpenAIChat:
    def __init__(self, endpoint: OpenAIEndpoint, model: str, *, identity: str | None = None,
                 options: dict | None = None):
        self.endpoint = endpoint
        self.model = model
        self.options = dict(options or {})
        profile = sha256(json.dumps(self.options, sort_keys=True).encode()).hexdigest()[:12]
        self.identity = identity or (f"{model}@{profile}" if self.options else model)

    def complete(self, messages: Sequence[dict[str, str]], *, max_tokens: int,
                 json_mode: bool = False) -> ModelResponse:
        payload = {**self.options, "model": self.model, "messages": list(messages),
                   "temperature": 0, "max_tokens": max_tokens, "stream": False}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        result = self.endpoint.post("chat/completions", payload)
        usage_data = result.get("usage") or {}
        usage = None
        if "prompt_tokens" in usage_data and "completion_tokens" in usage_data:
            details = usage_data.get("prompt_tokens_details") or {}
            usage = TokenUsage(usage_data["prompt_tokens"], usage_data["completion_tokens"],
                               details.get("cached_tokens") or 0)
        text = result["choices"][0]["message"]["content"]
        if not isinstance(text, str):
            raise ValueError("Chat response does not contain text")
        return ModelResponse(text, usage)


class ByteCounter:
    """Count UTF-8 bytes as deterministic units for offline examples."""

    identity = "utf8-bytes"

    def count(self, text: str) -> int:
        return len(text.encode("utf-8"))


class HuggingFaceCounter:
    def __init__(self, tokenizer_file: str | Path):
        try:
            from tokenizers import Tokenizer
        except ImportError as error:
            raise RuntimeError("Install idxmem[tokenizer] to use a tokenizer.json file") from error
        path = Path(tokenizer_file)
        self.identity = f"tokenizers:{sha256(path.read_bytes()).hexdigest()}"
        self._tokenizer = Tokenizer.from_file(str(path))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)
