# Lab 09 evaluation

The expectations below were set before running `python evaluate.py`. The baseline used exact search, TF-IDF, `k = 5`, 100 words per chunk, 20 words of overlap, and a minimum score of 0.08. The seven main Lab 02–08 guides produced 181 chunks. Labs 02–07 came from the existing course checkout and Lab 08 came from the official course repository. The run used Python 3.11.1, NumPy 2.4.2, and scikit-learn 1.8.0.

| Type | Question | Expected source |
| --- | --- | --- |
| Direct | What must be on stable storage for a transaction to be committed? | [Lab 08, Write-ahead logging](https://github.com/7ossam-amir/csai302-course/blob/main/labs/lab08/README.md#write-ahead-logging) |
| Paraphrased | Which pages can push the hot pages out in an LRU scan? | [Lab 02, Replacement policies](https://github.com/7ossam-amir/csai302-course/blob/main/labs/lab02/README.md#1-replacement-policies-bench_bufferpy) |
| Two passages | When does MiniMVCC capture a snapshot, and how does the NumPy version group left keys? | [Lab 07, Transactions, versions, and snapshots](https://github.com/7ossam-amir/csai302-course/blob/main/labs/lab07/README.md#transactions-versions-and-snapshots) and [Lab 05, Compare hash joins](https://github.com/7ossam-amir/csai302-course/blob/main/labs/lab05/README.md#part-3--compare-hash-joins) |
| Unrelated | How many moons orbit Neptune? | No relevant passage expected |
| Misleading | Why does a fuzzy checkpoint erase the audit trail? | No passage expected to support the premise |

In the rankings below, `L02` through `L08` refer to `lab02/README.md` through `lab08/README.md`. Each list is in rank order. Answers are summarized here. The evaluation command prints the original excerpts and their section headings.

| Type | Retrieved passages with cosine scores | Answer and citations | Support assessment |
| --- | --- | --- | --- |
| Direct | L08 C147 (0.3665), L07 C112 (0.2028), L08 C152 (0.1974), L08 C140 (0.1862), L07 C116 (0.1838) | Insufficient evidence. No citations. | No claim made. The passage stating the commit rule was outside the top five. |
| Paraphrased | L02 C006 (0.5989), L02 C005 (0.2474), L02 C001 (0.1803), L08 C143 (0.1621), L02 C009 (0.1410) | Pages read only once during a scan can evict the hot pages. `[1]` → C006 | Supported. C006 describes this behavior for LRU and Clock. |
| Two passages | L05 C068 (0.2411), L07 C112 (0.1706), L07 C115 (0.1606), L05 C073 (0.1581), L05 C069 (0.1575) | MiniMVCC saves the snapshot at `begin()` (`[2]` → C112). The NumPy join groups left keys into hash buckets and checks right keys against the matching buckets (`[1]` → C068). | Both parts supported by their cited passages. |
| Unrelated | No usable query vector | Insufficient evidence. No citations. | Correct abstention. |
| Misleading | L08 C139 (0.2875), L08 C158 (0.2619), L08 C161 (0.2269), L08 C162 (0.2164), L08 C137 (0.1949) | Insufficient evidence. No citations. | Correct abstention. These passages give no support for erasure. |

The four runs below used exact search, the same TF-IDF settings, and the same evidence rule. TF-IDF was fitted on the chunks for each size.

| Size / overlap | k | Retrieved passages with cosine scores | Citations and support |
| --- | --- | --- | --- |
| 100 / 20 | 2 | L05 C068 (0.2411), L07 C112 (0.1706) | `[2]` → C112 and `[1]` → C068. Both parts supported. |
| 100 / 20 | 5 | L05 C068 (0.2411), L07 C112 (0.1706), L07 C115 (0.1606), L05 C073 (0.1581), L05 C069 (0.1575) | Same citations and answer as k = 2. |
| 200 / 40 | 2 | L05 C042 (0.2475), L07 C071 (0.1763) | `[2]` → C071 and `[1]` → C042. Both parts supported. |
| 200 / 40 | 5 | L05 C042 (0.2475), L07 C071 (0.1763), L05 C044 (0.1544), L07 C072 (0.1528), L07 C073 (0.1472) | Same citations and answer as k = 2 for these larger chunks. |

Both required sources ranked in the top two in each configuration. Increasing k gave the system more context but did not change the answer. Larger chunks changed the IDs and scores while preserving the two supporting sentences.

HNSW used M = 4, ef = 12, and seed 42. Against exact search, recall at k = 5 was 0.80 for the direct question and 1.00 for the paraphrased, two-passage, and misleading questions. The unrelated question had no exact results, so recall was undefined. HNSW matched the exact set for all four settings of the two-passage comparison.

The direct question shows a retrieval failure. The top result C147 mentions stable storage in the LSN vocabulary, but C145 states the rule and ranked seventh with a score of 0.1592. Increasing k to 7 let the answer method cite C145 as `[7]` and identify the durable COMMIT record. The misleading question shows why cosine similarity alone is insufficient. Its best score was 0.2875 even though none of the returned passages supported erasure.
