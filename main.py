import argparse
from pathlib import Path

from documents import DEFAULT_DOCS, load_chunks
from rag import KnowledgeLens, build_prompt


def main():
    parser = argparse.ArgumentParser(description="Ask questions about CSAI302 Labs 02–08.")
    parser.add_argument("question", help="Question in quotes")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS, help="Course labs directory")
    parser.add_argument("--method", choices=("exact", "hnsw"), default="exact")
    parser.add_argument("--k", type=int, default=5, help="Number of passages to retrieve")
    parser.add_argument("--chunk-size", type=int, default=100, help="Words per chunk")
    parser.add_argument("--overlap", type=int, default=20, help="Overlapping words")
    parser.add_argument("--m", type=int, default=4, help="HNSW neighbors selected at insertion")
    parser.add_argument("--ef", type=int, default=12, help="HNSW search width")
    parser.add_argument("--min-score", type=float, default=0.08, help="Minimum cosine similarity")
    parser.add_argument("--debug", action="store_true", help="Show rankings and the full prompt")
    args = parser.parse_args()

    if min(args.k, args.m, args.ef) < 1:
        parser.error("k, M, and ef must be positive.")
    if not 0 <= args.min_score <= 1:
        parser.error("Minimum score must be between 0 and 1.")

    try:
        chunks = load_chunks(args.docs, args.chunk_size, args.overlap)
        lens = KnowledgeLens(chunks, m=args.m)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    hits = lens.retrieve(args.question, args.k, args.method, args.ef)
    prompt = build_prompt(args.question, hits)
    if args.debug:
        print(f"Search method: {args.method} (k={args.k}, minimum score={args.min_score})")
        print("Ranked passages:")
        for number, hit in enumerate(hits, 1):
            print(f"[{number}] {hit.score:.4f} | {hit.reference()}")
        if not hits:
            print("(no usable query vector)")
        print(f"\nPrompt\n{prompt}\n", flush=True)

    answer, citations = lens.generate(args.question, hits, args.min_score)
    print(f"Answer\n{answer}")
    print("\nSources")
    for number in citations:
        print(f"[{number}] {hits[number - 1].reference()}")
    if not citations:
        print("(none)")


if __name__ == "__main__":
    main()
