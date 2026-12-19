"""The baseline RAG pipeline: retrieve -> prompt -> generate -> cite."""

import logging
import re
import time
from dataclasses import dataclass, field

from shrag.generation.llm import LLM
from shrag.generation.prompts import NOT_FOUND, SYSTEM_PROMPT, build_user_prompt
from shrag.models import Chunk, RetrievedChunk
from shrag.retrieval.base import Retriever

logger = logging.getLogger(__name__)

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Citation:
    """A source number used in the answer, mapped back to its chunk."""

    number: int
    chunk: Chunk


@dataclass(frozen=True)
class Answer:
    """Everything produced for one question (later phases score and monitor this)."""

    question: str
    text: str
    answerable: bool  # False if the model said the documents do not contain the answer
    citations: list[Citation]
    retrieved: list[RetrievedChunk]  # all candidates from the search
    context: list[RetrievedChunk]  # the ones actually shown to the LLM
    invalid_citations: list[int] = field(default_factory=list)  # numbers with no source
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0


class AnswerGenerator:
    """Turns already-retrieved chunks into a cited answer. Retrieval-agnostic."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def generate(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        context_size: int,
        retrieval_ms: float = 0.0,
    ) -> Answer:
        """Show the LLM the first `context_size` chunks of `retrieved` and parse its citations."""
        if not retrieved:  # nothing to ground an answer on: do not ask the LLM
            logger.warning("Empty retrieval for %r", question)
            return Answer(question, NOT_FOUND, False, [], [], [], retrieval_ms=retrieval_ms)

        context = retrieved[:context_size]
        start = time.perf_counter()
        text = self.llm.generate(SYSTEM_PROMPT, build_user_prompt(question, context))
        generation_ms = (time.perf_counter() - start) * 1000

        citations, invalid = self._extract_citations(text, context)
        answerable = NOT_FOUND.rstrip(".").lower() not in text.lower()
        return Answer(
            question, text, answerable, citations, retrieved, context, invalid,
            retrieval_ms, generation_ms,
        )

    @staticmethod
    def _extract_citations(
        text: str, context: list[RetrievedChunk]
    ) -> tuple[list[Citation], list[int]]:
        """Map [n] markers to chunks. Numbers outside the context are invented, so flagged."""
        citations: list[Citation] = []
        invalid: list[int] = []
        for number in dict.fromkeys(int(n) for n in _CITATION.findall(text)):
            if 1 <= number <= len(context):
                citations.append(Citation(number, context[number - 1].chunk))
            else:
                invalid.append(number)
        return citations, invalid


class BaselineRAG:
    """Plain RAG with no self-healing. It is the yardstick for the improved version."""

    def __init__(self, retriever: Retriever, llm: LLM, top_k: int, context_size: int) -> None:
        if not 0 < context_size <= top_k:
            raise ValueError("context_size must be between 1 and top_k")
        self.retriever = retriever
        self.llm = llm
        self.generator = AnswerGenerator(llm)
        self.top_k = top_k
        self.context_size = context_size

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        start = time.perf_counter()
        retrieved = self.retriever.retrieve(question, self.top_k)
        retrieval_ms = (time.perf_counter() - start) * 1000
        return self.generator.generate(question, retrieved, self.context_size, retrieval_ms)
