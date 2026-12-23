"""Custom Retrieval-Augmented Generation pipeline (no framework chains)."""

import logging
import uuid
from dataclasses import dataclass

from app.prompts.query_rewrite import QUERY_REWRITE_SYSTEM_PROMPT, build_query_rewrite_prompt
from app.prompts.rag import RAG_SYSTEM_PROMPT, build_rag_prompt
from app.schemas.chat import ChatMessage, Source, StandaloneQuery
from app.services.llm_service import LLMClient
from app.services.retrieval_service import RetrievalService, RetrievedChunk

logger = logging.getLogger(__name__)

NO_CONTEXT_ANSWER = (
    "I couldn't find information about that in the uploaded documents, so I can't answer "
    "it reliably. Try rephrasing the question or upload a document that covers it."
)


@dataclass(frozen=True, slots=True)
class RagAnswer:
    """Answer text, the query actually used for retrieval, and its sources."""

    answer: str
    retrieval_query: str
    sources: list[Source]


class RagService:
    """Rewrite -> retrieve -> build grounded prompt -> generate -> cite."""

    def __init__(self, llm: LLMClient, retrieval: RetrievalService) -> None:
        self._llm = llm
        self._retrieval = retrieval

    async def rewrite_query(self, message: str, history: list[ChatMessage]) -> str:
        """Turn a follow-up ("Can I carry them forward?") into a standalone query.

        Skipped when there is no history, because there is nothing to resolve.
        """
        if not history:
            return message
        result = await self._llm.generate_structured(
            QUERY_REWRITE_SYSTEM_PROMPT,
            build_query_rewrite_prompt(message, history),
            StandaloneQuery,
        )
        query = result.query.strip()
        return query or message

    async def answer(
        self,
        message: str,
        history: list[ChatMessage],
        document_ids: list[uuid.UUID] | None = None,
    ) -> RagAnswer:
        """Answer ``message`` from the documents.

        If no chunk passes the similarity threshold the LLM is *not* called:
        returning a fixed "not found" answer is the most reliable way to avoid
        hallucinating.
        """
        query = await self.rewrite_query(message, history)
        chunks = await self._retrieval.retrieve(query, document_ids)
        logger.info(
            "Retrieval finished", extra={"hits": len(chunks), "rewritten": query != message}
        )
        if not chunks:
            return RagAnswer(answer=NO_CONTEXT_ANSWER, retrieval_query=query, sources=[])

        # The user's own wording is the question; the rewrite only drives retrieval.
        prompt = build_rag_prompt(message, chunks, history)
        answer = await self._llm.generate_text(RAG_SYSTEM_PROMPT, prompt)
        return RagAnswer(answer=answer, retrieval_query=query, sources=self._sources(chunks))

    @staticmethod
    def _sources(chunks: list[RetrievedChunk]) -> list[Source]:
        """One source per (document, page), keeping the best score."""
        best: dict[tuple[uuid.UUID, int | None], RetrievedChunk] = {}
        for chunk in chunks:
            key = (chunk.document_id, chunk.page_number)
            if key not in best or chunk.score > best[key].score:
                best[key] = chunk
        return [
            Source(
                document_id=chunk.document_id,
                file_name=chunk.file_name,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                similarity_score=round(chunk.score, 4),
            )
            for chunk in sorted(best.values(), key=lambda c: c.score, reverse=True)
        ]
