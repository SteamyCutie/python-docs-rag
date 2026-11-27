import json
from pathlib import Path

CORPUS = Path(__file__).resolve().parents[1] / "corpus/docs.jsonl"


def windows(words, size=64, overlap=16):
    for start in range(0, len(words), size - overlap):
        yield " ".join(words[start:start + size])
        if start + size >= len(words):
            break


def paragraphs(text):
    pending = []
    for paragraph in text.split("\n\n"):
        words = paragraph.split()
        if pending and len(pending) + len(words) > 72:
            yield " ".join(pending)
            pending = []
        if len(words) > 72:
            yield from windows(words)
        else:
            pending.extend(words)
    if pending:
        yield " ".join(pending)


def chunks(strategy):
    for line in CORPUS.read_text(encoding="utf-8").splitlines():
        doc = json.loads(line)
        heading = doc["source"] + "." + doc["section"]
        pieces = paragraphs(doc["text"]) if strategy == "section" else windows(doc["text"].split())
        for position, text in enumerate(pieces):
            yield (heading + "#" + str(position), heading, position, text, doc["url"])
