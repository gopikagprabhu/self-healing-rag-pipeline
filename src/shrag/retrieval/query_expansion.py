"""Query expansion: ask the LLM for alternative phrasings of the question."""

import logging
import re

from shrag.generation.llm import LLM

logger = logging.getLogger(__name__)

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
_MAX_LENGTH = 300  # anything longer is probably not a search query

SYSTEM_PROMPT = """You rewrite search queries for a document search engine.
Given a question, write alternative versions that use different wording (synonyms,
more formal or more specific phrasing). Rules:
- Keep names, numbers, codes and technical terms exactly as written.
- Do not answer the question and do not add facts.
- Output only the rewrites, one per line, with no numbering or explanation."""


class QueryExpander:
    def __init__(self, llm: LLM, n: int = 3) -> None:
        if n <= 0:
            raise ValueError("n must be positive")
        self.llm = llm
        self.n = n

    def expand(self, query: str) -> list[str]:
        """The original query first, then up to n distinct rewrites.

        If the LLM is unavailable, returns just the original so search still works.
        """
        try:
            reply = self.llm.generate(SYSTEM_PROMPT, f"Question: {query}\nRewrites:")
        except RuntimeError as exc:
            logger.warning("Query expansion skipped: %s", exc)
            return [query]

        queries = [query]
        seen = {query.casefold()}
        for line in reply.splitlines():
            candidate = _BULLET.sub("", line).strip().strip('"')
            if candidate and len(candidate) <= _MAX_LENGTH and candidate.casefold() not in seen:
                seen.add(candidate.casefold())
                queries.append(candidate)
            if len(queries) > self.n:
                break
        return queries
