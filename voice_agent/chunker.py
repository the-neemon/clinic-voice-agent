"""Split a streaming LLM reply into pieces for TTS.

The first piece is cut as early as possible (first clause, or N words) so audio
can start while the LLM is still writing. Later pieces follow sentence ends,
which keeps the TTS prosody natural.
"""
import re

_NOT_ABBREV = r"(?<!Dr)(?<!Mr)(?<!Ms)(?<!St)(?<!\d)"
_CLAUSE_END = re.compile(_NOT_ABBREV + r"(?:[,;:।]|[.?!])\s")
_SENTENCE_END = re.compile(_NOT_ABBREV + r"[.?!।]\s")
_MARKUP = re.compile(r"[*_#`~>\[\]]")


class Chunker:
    def __init__(self, first_chunk_words: int | None = 6, max_words: int = 25):
        self.first_words = first_chunk_words
        self.max_words = max_words
        self.buf = ""
        self.sent_first = False

    def push(self, token: str) -> list[str]:
        self.buf += _MARKUP.sub("", token)
        out = []
        while True:
            piece = self._cut()
            if not piece:
                return out
            out.append(piece)

    def flush(self) -> list[str]:
        piece, self.buf = self.buf.strip(), ""
        return [piece] if piece else []

    def _cut(self) -> str | None:
        if not self.sent_first and self.first_words is None:
            return None  # "naive" mode: wait for the whole reply
        pattern = _CLAUSE_END if not self.sent_first else _SENTENCE_END
        limit = self.first_words if not self.sent_first else self.max_words
        m = pattern.search(self.buf)
        end = m.end() if m else None
        if end is None:
            words = self.buf.split(" ")
            # only cut on a finished word (the buffer ends with a space)
            if len(words) > limit and self.buf.endswith(" "):
                end = len(" ".join(words[:limit])) + 1
        if end is None:
            return None
        piece, self.buf = self.buf[:end].strip(), self.buf[end:]
        self.sent_first = True
        return piece or None
