import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer

from documents import Chunk
from search import HNSW, exact_search, unit_vectors


INSUFFICIENT = "Insufficient evidence in the retrieved passages."


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float

    def reference(self):
        location = f" | {self.chunk.heading}" if self.chunk.heading else ""
        return f"{self.chunk.id} | {self.chunk.source}{location}"


class KnowledgeLens:
    def __init__(self, chunks, m=4):
        self.chunks = chunks
        self.model = TfidfVectorizer(stop_words="english")
        texts = [f"{chunk.heading}\n{chunk.text}" for chunk in chunks]
        self.vectors = unit_vectors(self.model.fit_transform(texts).toarray())
        self.m = m
        self.index = None

    def retrieve(self, question, k, method, ef):
        query = unit_vectors(self.model.transform([question]).toarray()[0])
        if not query.any():
            return []

        if method == "hnsw":
            if self.index is None:
                self.index = HNSW(self.vectors, m=self.m)
            matches = self.index.search(query, k, ef)
        else:
            matches = exact_search(self.vectors, query, k)
        return [Hit(self.chunks[index], score) for index, score in matches]

    def generate(self, question, hits, min_score):
        evidence = [(number, hit) for number, hit in enumerate(hits, 1)
                    if hit.score > 0 and hit.score >= min_score]
        if not evidence:
            return INSUFFICIENT, []

        analyze = self.model.build_analyzer()
        framing = {"can", "does", "explain", "happen", "happens", "tell"}

        def terms(text):
            return {word.removesuffix("s") if len(word) > 4 and not word.endswith("ss")
                    else word for word in analyze(text) if word not in framing}

        candidates = []
        for number, hit in evidence:
            for sentence in sentences(hit.chunk.text):
                candidates.append((number, sentence, terms(sentence)))

        parts = re.split(r",?\s+and\s+(?=(?:what|when|where|why|how|which|who)\b)",
                         question, flags=re.IGNORECASE)
        extracts = []
        for part in parts:
            required = terms(part)
            matches = [(number, sentence) for number, sentence, words in candidates
                       if required and required <= words]
            if not matches:
                return INSUFFICIENT, []

            part_vector = self.model.transform([part])
            sentence_vectors = self.model.transform([sentence for _, sentence in matches])
            scores = (sentence_vectors @ part_vector.T).toarray().ravel()
            choice = matches[int(scores.argmax())]
            if choice not in extracts:
                extracts.append(choice)

        answer = "\n".join(f"{sentence} [{number}]" for number, sentence in extracts)
        return answer, sorted({number for number, _ in extracts})


def sentences(text):
    blocks = re.split(r"\n\s*\n|\n(?=\s*(?:[-*] |\d+\. |\|))", text)
    for block in blocks:
        block = re.sub(r"^\s*(?:[-*] |\d+\. )", "", block).strip()
        if not block or block.startswith(("|", "```", "~~~", "![")):
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(block.split())):
            if sentence.endswith(".") and len(sentence.split()) >= 5:
                yield sentence


def build_prompt(question, hits):
    context = "\n\n".join(f"[{number}] {hit.reference()}\n{hit.chunk.text}"
                         for number, hit in enumerate(hits, 1))
    return (
        "Answer only from the evidence below. Cite the numbered passages that support "
        "each claim, such as [1]. Say if the evidence is insufficient.\n\n"
        f"Question: {question}\n\nEvidence:\n{context or '(none)'}"
    )
