# Text chunking: split long text into overlapping pieces for a model.
from __future__ import annotations

CHUNK_SIZE = 3000           # max characters in a chunk
CHUNK_OVERLAP = 200         # overlap between chunks
MAX_CHUNKS = 200            # max number of chunks to return
MIN_TAIL = 100              # a final piece smaller than this gets merged back


class ChunkError(ValueError):
    pass    # bad arguments, or too many chunks

def chunk(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    # split text into overlapping chunks, breaking on natural boundaries
    if not isinstance(text, str):
        raise ChunkError("text must be a string")
    if size <= 0:
        raise ChunkError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ChunkError("overlap must be >= 0 and less than size")

    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            end = _split_point(text, start, end)
        piece = text[start:end].strip()

        if piece:
            chunks.append(piece)
        if len(chunks) > MAX_CHUNKS:
            raise ChunkError(
                f"text produces more than {MAX_CHUNKS} chunks; "
                f"split the document or raise MAX_CHUNKS"
            )
        if end >= len(text):
            break                                   # reached the end: stop
        start = max(end - overlap, start + 1)       # always move forward

    if len(chunks) > 1 and len(chunks[-1]) < MIN_TAIL:
        tail = chunks.pop()                     # pop first: the index shifts
        chunks[-1] = f"{chunks[-1]} {tail}"
    return chunks


def _split_point(text: str, start: int, end: int) -> int:
    # best boundary in the second half of the window: paragraph, sentence, line, word
    floor = start + (end - start) // 2          # floor of the second half
    for sep in ["\n\n", ". ", "\n", " "]:
        pos = text.rfind(sep, floor, end)
        if pos != -1:
            return pos + len(sep)                
    return end                                  # no boundary: hard cut
