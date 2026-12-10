"""Split page text into overlapping, word-aligned chunks."""

from app.core.config import settings
from app.models.document import DocumentChunk, DocumentPage


class ChunkingService:
    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ):
        # Fall back to configured values when not passed explicitly
        self.chunk_size = settings.chunk_size if chunk_size is None else chunk_size
        self.chunk_overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

    def chunk_pages(self, pages: list[DocumentPage]) -> list[DocumentChunk]:
        """Chunk every page; chunks never cross page boundaries (keeps citations exact)."""
        chunks: list[DocumentChunk] = []
        for page in pages:
            chunks.extend(self._chunk_page(page))
        return chunks

    def _chunk_page(self, page: DocumentPage) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        current_words: list[str] = []

        for word in page.text.split():
            candidate_text = " ".join(current_words + [word])

            # Adding this word would exceed the limit -> close current chunk
            if current_words and len(candidate_text) > self.chunk_size:
                chunks.append(self._make_chunk(page, len(chunks) + 1, current_words))
                current_words = self._overlap_tail(current_words)

            current_words.append(word)

        if current_words:
            chunks.append(self._make_chunk(page, len(chunks) + 1, current_words))

        return chunks

    def _overlap_tail(self, words: list[str]) -> list[str]:
        """Return trailing words whose joined length fits within chunk_overlap."""
        tail: list[str] = []
        length = 0

        for word in reversed(words):
            word_length = len(word) + (1 if tail else 0)  # +1 for the joining space
            if length + word_length > self.chunk_overlap:
                break
            tail.insert(0, word)
            length += word_length

        return tail

    @staticmethod
    def _make_chunk(page: DocumentPage, number: int, words: list[str]) -> DocumentChunk:
        return DocumentChunk(
            chunk_id=f"{page.document_name}-{page.page_number}-{number}",
            document_name=page.document_name,
            page_number=page.page_number,
            text=" ".join(words),
        )
