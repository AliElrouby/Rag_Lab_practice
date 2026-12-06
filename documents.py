import re
from dataclasses import dataclass
from pathlib import Path


DEFAULT_DOCS = Path(__file__).parent / "data" / "labs"


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    heading: str
    text: str


def markdown_sections(text):
    headings = []
    lines = []
    fence = ""

    for line in text.splitlines():
        marker = re.match(r"^\s*(```+|~~~+)", line)
        if marker:
            if not fence:
                fence = marker[1]
            elif marker[1].startswith(fence) and line.strip() == marker[1]:
                fence = ""

        heading = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if heading and not fence:
            yield " / ".join(title for _, title in headings), "\n".join(lines)
            depth = len(heading[1])
            headings = [(level, title) for level, title in headings if level < depth]
            headings.append((depth, heading[2]))
            lines = []
        else:
            lines.append(line)

    yield " / ".join(title for _, title in headings), "\n".join(lines)


def load_chunks(docs, size, overlap):
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than size.")

    paths = [docs / f"lab{number:02}" / "README.md" for number in range(2, 9)]
    missing = [path.parent.name for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"Missing guides in {docs}: {', '.join(missing)}. See README.md.")

    chunks = []
    for path in paths:
        source = path.relative_to(docs).as_posix()
        for heading, body in markdown_sections(path.read_text(encoding="utf-8-sig")):
            words = list(re.finditer(r"\S+", body))
            for start in range(0, len(words), size - overlap):
                end = min(start + size, len(words))
                text = body[words[start].start():words[end - 1].end()]
                chunks.append(Chunk(f"C{len(chunks) + 1:03}", source, heading, text))
                if end == len(words):
                    break

    if not chunks:
        raise ValueError("The guides contain no text to index.")
    return chunks
