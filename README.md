# KnowledgeLens · Lab 09

KnowledgeLens answers questions about the [CSAI302 lab guides](https://github.com/7ossam-amir/csai302-course/tree/main/labs) from Lab 02 through Lab 08. It runs offline with TF-IDF, NumPy cosine search, and an extractive answer method.

Install the dependencies in your Python environment, then ask a question in quotes.

```powershell
python -m pip install -r requirements.txt
python main.py "Which pages can push the hot pages out in an LRU scan?"
python main.py "When does MiniMVCC capture a snapshot?" --method hnsw --debug
```

The app looks for `data/labs/lab02/README.md` through `data/labs/lab08/README.md`. The local input copies are ignored by Git. In a fresh checkout, point `--docs` to the `labs` directory of a current [course repository copy](https://github.com/7ossam-amir/csai302-course) or place the seven main lab README files in the default locations.

```powershell
python main.py "When does MiniMVCC capture a snapshot?" --docs "C:\path\to\csai302-course\labs"
python evaluate.py
```

Use `python main.py --help` for all options. The default search is exact with `--k 5`, `--chunk-size 100`, `--overlap 20`, and `--min-score 0.08`. HNSW also takes `--m 4` and `--ef 12`. The HNSW search width is at least `k`.

| File | Purpose |
| --- | --- |
| `documents.py` | Splits Markdown sections into overlapping word windows and keeps each chunk's ID, source path, heading, and text. |
| `search.py` | Implements exact cosine k-NN and HNSW. Construction uses seeded random levels and selects up to M earlier neighbors per layer, with reverse links. |
| `rag.py` | Fits TF-IDF, constructs the numbered prompt, and extracts cited sentences. |
| `main.py` | Runs a query and displays the answer and citations. Debug mode adds ranked scores and the full prompt. |
| `evaluate.py` | Repeats the questions and compares HNSW with exact search. See [EVALUATION.md](EVALUATION.md) for the recorded results. |

The offline answer method uses the same numbered passages shown in the debug prompt. A passage must have a positive cosine score and meet the configured minimum. Each question clause needs a sentence containing its content terms after stop-word removal and simple plural normalization. The app quotes the selected sentences and cites the passages they came from. It reports insufficient evidence when the question has no usable vector or a clause has no matching sentence. This word matching rule can miss valid paraphrases and does not verify that a sentence entails a claim.
