# Tests for saaransh.chunker.
import pytest

from saaransh.chunker import MAX_CHUNKS, ChunkError, chunk


def test_empty_returns_nothing():
    assert chunk("") == []
    assert chunk("   \n\t ") == []


def test_short_text_is_one_chunk():
    assert chunk("hello") == ["hello"]


def test_long_text_splits_and_respects_size():
    parts = chunk(("Paragraph one is here. " * 40 + "\n\n") * 30)
    assert len(parts) > 1
    assert all(len(p) <= 3000 for p in parts)
    assert all(p.strip() for p in parts)


def test_overlap_is_kept():
    parts = chunk(("Paragraph one is here. " * 40 + "\n\n") * 30)
    assert all(parts[i + 1][:40] in parts[i] for i in range(len(parts) - 1))


def test_deterministic():
    text = "sentence. " * 2000
    assert chunk(text) == chunk(text)


def test_no_separators_does_not_hang():
    assert len(chunk("a" * 20000)) == 8


def test_two_chunks_with_tiny_tail_does_not_crash():
    assert chunk("ab", size=1, overlap=0) == ["a b"]


def test_tiny_tail_is_merged():
    assert len(chunk("x" * 3000 + " " + "y" * 20, overlap=0)) == 1


def test_non_string_raises():
    with pytest.raises(ChunkError, match="string"):
        chunk(None)


def test_bad_size_raises():
    with pytest.raises(ChunkError, match="positive"):
        chunk("a", size=0)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ChunkError, match="overlap"):
        chunk("a", size=100, overlap=100)


def test_chunk_cap_raises():
    with pytest.raises(ChunkError, match="more than"):
        chunk("a" * (MAX_CHUNKS * 20), size=10, overlap=0)
