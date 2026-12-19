"""Talk to a local LLM through Ollama."""

import logging
import re
from typing import Any, Protocol

logger = logging.getLogger(__name__)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLM(Protocol):
    """What the pipeline needs from a language model."""

    model_name: str

    def generate(self, system: str, user: str) -> str: ...


class OllamaLLM:
    """Chat with a model served by a local Ollama server (free, runs offline)."""

    def __init__(
        self,
        model_name: str,
        host: str,
        temperature: float = 0.0,
        client: Any = None,
        num_ctx: int = 8192,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature  # 0 = as repeatable as the model allows
        # Ollama silently cuts prompts that exceed its context window, and its default is
        # small. 8192 tokens fits ~10 retrieved chunks plus the question and instructions.
        self.num_ctx = num_ctx
        if client is None:
            import ollama

            client = ollama.Client(host=host)
        self._client = client

    def _chat(self, messages: list[dict[str, str]], **extra: Any) -> str:
        response = self._client.chat(
            model=self.model_name,
            messages=messages,
            options={"temperature": self.temperature, "num_ctx": self.num_ctx},
            **extra,
        )
        return response["message"]["content"] or ""

    def generate(self, system: str, user: str) -> str:
        """Return the model's reply. Raises RuntimeError if Ollama cannot answer."""
        import ollama

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            try:
                # Turn off "thinking" mode: faster, and we only want the final answer.
                text = self._chat(messages, think=False)
            except ollama.ResponseError as exc:
                if "think" not in str(exc).lower():
                    raise
                logger.info("Model %s has no thinking mode; retrying", self.model_name)
                text = self._chat(messages)
        except ollama.ResponseError as exc:
            raise RuntimeError(
                f"Ollama error: {exc}. Is the model pulled? Try: ollama pull {self.model_name}"
            ) from exc
        except ConnectionError as exc:
            raise RuntimeError("Cannot reach Ollama. Start the Ollama app and retry.") from exc
        return _THINK_BLOCK.sub("", text).strip()
