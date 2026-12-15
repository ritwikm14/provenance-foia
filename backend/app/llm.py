"""LLM access behind one small interface; every call returns a validated Pydantic object."""

import hashlib
import time
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import settings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model could not produce valid output; callers must fail closed."""


class LLMCall(BaseModel):
    model: str
    prompt_sha256: str
    attempts: int
    latency_ms: int
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    def structured(
        self, system: str, user: str, schema: type[T], max_attempts: int = 2
    ) -> tuple[T, LLMCall]: ...


class OllamaClient:
    def __init__(
        self,
        model: str = settings.llm_model,
        base_url: str = settings.ollama_url,
        think: bool = settings.llm_think,
        num_ctx: int = settings.llm_num_ctx,
        seed: int = settings.llm_seed,
        timeout_s: float = settings.llm_timeout_s,
    ):
        self.model = model
        self.think = think
        self.options = {"temperature": 0, "seed": seed, "num_ctx": num_ctx}
        self.http = httpx.Client(base_url=base_url, timeout=timeout_s)

    def available_models(self) -> list[str]:
        return [m["name"] for m in self.http.get("/api/tags").raise_for_status().json()["models"]]

    def structured(
        self, system: str, user: str, schema: type[T], max_attempts: int = 2
    ) -> tuple[T, LLMCall]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        digest = hashlib.sha256(f"{self.model}\n{system}\n{user}".encode()).hexdigest()
        started = time.perf_counter()
        prompt_tokens = completion_tokens = 0
        last_error = ""
        for attempt in range(1, max_attempts + 1):
            try:
                resp = self.http.post(
                    "/api/chat",
                    json={
                        "model": self.model,
                        "messages": messages,
                        "format": schema.model_json_schema(),
                        "think": self.think,
                        "stream": False,
                        "options": self.options,
                    },
                )
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise LLMError(f"Ollama request failed: {exc}") from exc
            body = resp.json()
            prompt_tokens += body.get("prompt_eval_count", 0)
            completion_tokens += body.get("eval_count", 0)
            content = body["message"]["content"]
            try:
                parsed = schema.model_validate_json(content)
            except ValidationError as exc:
                last_error = str(exc)
                messages += [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": "Your output did not match the required schema:\n"
                        f"{last_error}\nReturn corrected JSON only.",
                    },
                ]
                continue
            return parsed, LLMCall(
                model=self.model,
                prompt_sha256=digest,
                attempts=attempt,
                latency_ms=int((time.perf_counter() - started) * 1000),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        raise LLMError(f"invalid output after {max_attempts} attempts: {last_error[:500]}")
