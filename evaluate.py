import argparse
from pathlib import Path

from documents import DEFAULT_DOCS, load_chunks
from rag import KnowledgeLens


# These expectations are specified before running retrieval.
CASES = [
    (
        "Direct",
        "What must be on stable storage for a transaction to be committed?",
        "lab08/README.md, Write-ahead logging",
    ),
    (
        "Paraphrased",
        "Which pages can push the hot pages out in an LRU scan?",
        "lab02/README.md, Replacement policies",
    ),
    (
        "Two passages",
        "When does MiniMVCC capture a snapshot, and how does the NumPy version group left keys?",
        "lab07/README.md, Transactions, versions, and snapshots; "
        "lab05/README.md, Compare hash joins",
    ),
    ("Unrelated", "How many moons orbit Neptune?", "None"),
    ("Misleading", "Why does a fuzzy checkpoint erase the audit trail?", "None"),
]

MIN_SCORE = 0.08
EF = 12


def show_run(lens, question, k):
    exact = lens.retrieve(question, k, "exact", EF)
    approximate = lens.retrieve(question, k, "hnsw", EF)
    answer, citations = lens.generate(question, exact, MIN_SCORE)

    for number, hit in enumerate(exact, 1):
        print(f"[{number}] {hit.score:.4f} | {hit.reference()}")
    if not exact:
        print("(no usable query vector)")
    print(answer)
    print("Citations:", ", ".join(exact[number - 1].chunk.id for number in citations) or "none")

    exact_ids = {hit.chunk.id for hit in exact}
    approximate_ids = [hit.chunk.id for hit in approximate]
    print("HNSW results:", ", ".join(approximate_ids) or "none")
    if exact_ids:
        recall = len(exact_ids.intersection(approximate_ids)) / len(exact_ids)
        print(f"HNSW recall@{k} vs exact: {recall:.2f}")
    else:
        print(f"HNSW recall@{k} vs exact: n/a")


def main():
    parser = argparse.ArgumentParser(description="Repeat the Lab 09 retrieval experiment.")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    args = parser.parse_args()

    try:
        baseline = KnowledgeLens(load_chunks(args.docs, size=100, overlap=20))
        larger = KnowledgeLens(load_chunks(args.docs, size=200, overlap=40))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Baseline: exact TF-IDF, k=5, 100 words, 20 overlap ({len(baseline.chunks)} chunks)")
    for label, question, expected_source in CASES:
        print(f"\n{label}: {question}\nExpected: {expected_source}")
        show_run(baseline, question, k=5)

    question = CASES[2][1]
    for lens, size, overlap in [(baseline, 100, 20), (larger, 200, 40)]:
        for k in (2, 5):
            if lens is baseline and k == 5:
                continue
            print(f"\nTwo-passage comparison: k={k}, {size} words, {overlap} overlap")
            show_run(lens, question, k)


if __name__ == "__main__":
    main()
