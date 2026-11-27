# Python file and archive documentation assistant

Ask a natural-language question about Python's file and archive APIs and receive a short answer with a documentation link and a local chunk ID. The corpus contains 72 real CPython 3.12.10 docstrings across `pathlib`, `shutil`, `tempfile`, `zipfile` and `tarfile`. For example, “What happens to the source when a move crosses filesystems?” needs a specific paragraph inside `shutil.move`. Finding the module alone is insufficient.

## Quick start

Use Python 3.10+ with SQLite extension loading enabled. From the repository root:

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py index
python app.py search "How does a ZIP integrity check report the damaged file?"
```

First use downloads the embedding and reranking models to `.cache/models/`. To run with a populated cache and no network model downloads, set `HF_HUB_OFFLINE=1`. No API key is required to index, search or compare retrievers.

For cited answers, set `OPENAI_API_KEY` and optionally `OPENAI_MODEL` in your shell. Alternatively, point `OPENAI_BASE_URL` at a local OpenAI-compatible chat server that supports JSON responses (the evaluation judge also uses JSON Schema), and set `OPENAI_MODEL` to its served name. The example environment file documents these variables. The generator receives the retrieved passages and question. The verifier receives the selected passage and the question.

```sh
python app.py ask "What does ZipFile.testzip return if a file is damaged?"
python app.py index --strategy fixed
python app.py search "How do I copy file-like objects?" --index indexes/fixed.sqlite --mode vector -k 3
python -m unittest discover -s tests -v
python -m eval.run --retrieval-only --output retrieval.json
python -m eval.run --output results.json
```

## Architecture

```mermaid
flowchart LR
  D[CPython documentation snapshot] --> C[Chunk within API section]
  C --> B[BM25 token index]
  C --> E[MiniLM embeddings]
  E --> V[(SQLite + sqlite-vec)]
  Q[Question] --> B
  Q --> V
  B --> F[Reciprocal rank fusion]
  V --> F
  F --> X[MS MARCO cross-encoder]
  X --> L[LLM selects a supporting passage]
  L --> G[Validate ID and check passage sufficiency]
  G --> A[Cited answer or abstention]
```

**Indexing.** The fixed chunker uses 64 words with 16 words of overlap. The section-aware alternative packs paragraphs within each API heading, up to 72 words, and splits oversized paragraphs. Both preserve source URL, heading, position and stable chunk ID. A content/configuration fingerprint makes unchanged builds a no-op. Changed builds write a new SQLite file and replace the old index after a successful commit.

**Retrieval.** BM25 handles exact identifiers. The 384-dimensional MiniLM encoder supports cosine nearest-neighbor lookup in sqlite-vec. Hybrid search merges up to 12 results per retriever by reciprocal rank fusion (constant 60). The cross-encoder jointly scores the question and each fused candidate before returning the top three. Titles are included in both embedding and lexical representations.

**Generation.** The model chooses one supporting passage or abstains. The renderer copies the text and attaches the chunk ID and source URL from that retrieved record. Empty, malformed or out-of-range selections yield “I don't know.” A second model call checks whether a reader could answer the question from the chosen passage alone. A missing-evidence verdict also triggers abstention. A genuine quote can still answer the wrong question, so answer relevance and false answers to unanswerable questions are measured separately.

## Measured results

Retrieval on the 24 answerable questions. Each row uses the same evidence labels and cutoff.

| Chunking | Retrieval | Recall@3 | MRR@3 | Precision@3 |
|---|---|---:|---:|---:|
| Fixed | BM25 | 0.792 | 0.722 | 0.264 |
| Fixed | Vector | 0.958 | 0.938 | 0.319 |
| Fixed | Hybrid fusion | 0.917 | 0.819 | 0.306 |
| Fixed | Hybrid + cross-encoder | 1.000 | 0.868 | 0.333 |
| Section | BM25 | 0.875 | 0.750 | 0.292 |
| Section | Vector | 1.000 | 0.938 | 0.333 |
| Section | Hybrid fusion | 0.958 | 0.882 | 0.319 |
| Section | Hybrid + cross-encoder | 0.958 | 0.917 | 0.319 |

Holding section boundaries and the candidate pool constant, reranking raised MRR@3 from **0.882 to 0.917** while recall held at **23/24**. Vector search alone found supporting evidence for **24/24** and achieved the highest MRR. It is a good lower-compute choice for this corpus. The CLI defaults to the reranked configuration used in the answer evaluation. The section index has 94 chunks and the fixed index has 98.

Full per-question rankings, gold chunk IDs, cited answers and judge labels are in [the evaluation output](eval/results.json).

### Answer quality and abstention

| Outcome on the same 27 questions | Passage selection alone | With sufficiency check |
|---|---:|---:|
| Answerable questions resolved, reference review | 22/24 | 18/24 |
| Correct abstentions on unanswerable questions | 0/3 | 3/3 |
| Reference-review relevance across all questions | 22/27 | 21/27 |

The sufficiency check stopped the system from returning a disk-usage API description when asked for the actual free space on the user's machine. It also suppressed five answers to answerable questions, including a correct description of cross-filesystem moves. The CLI keeps this conservative behavior.

The final LLM judge scored **faithfulness at 27/27** and **relevance at 22/27**. Eight of those faithfulness passes were abstentions; the other 19 outputs were exact quotations from the cited chunks. A separate [reference-based review](eval/reference-review.jsonl) agreed with the judge on relevance for 26/27 questions. On q06 the judge accepted a passage listing tar members, although it omitted the requested rule for duplicate names. The reference review scored that answer incorrect. Generation and judging used the same small model, and both prompts were developed on this set. These are development-set measurements.

An earlier [sentence-selection run](eval/sentence-baseline.json) shows why answer selection matters even after successful retrieval. On q09 it quoted the types accepted as input by `extractfile` and omitted the requested return type. Whole-passage selection preserved the return type in the final answer. Paraphrases can still lead to a neighboring API: in a separate CLI check, a question about passing a string to `ZipFile.writestr` received a citation for `ZipFile.open`.

## Reproducing the benchmark

The [golden set](eval/golden.jsonl) pairs each answerable question with a reference answer, API heading and an identifying evidence substring. The same labels map to different chunk boundaries. A hit requires the heading **and** the evidence text. Retrieval scores average over answerable questions. Recall@3 counts the fraction of relevant chunks retrieved, precision@3 counts relevant results per three slots, and MRR@3 uses the first relevant rank or zero.

The answer benchmark uses the section-aware reranked configuration. A binary LLM judge sees the question, reference, candidate and cited text. Faithfulness requires support for every claim. Relevance requires answering all essential parts. Abstentions have no unsupported claims and earn relevance only for an unanswerable question. Set `JUDGE_MODEL` to use a different model on the same endpoint. The published benchmark is a small in-domain diagnostic; it does not establish accuracy on arbitrary Python questions.

### Local model used for the published run

Generation and judging used Qwen2.5-1.5B-Instruct Q4_K_M, served by llama.cpp build b12815 at temperature zero. From the repo root, start the server in a separate terminal and set the environment below in the evaluation shell. For PowerShell use `$env:NAME='value'` in place of `export`. The Q4_K_M file SHA-256 was `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`. [Model files](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)

```sh
llama-server -m /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 18874 --alias qwen2.5-1.5b-instruct -c 4096 -np 1
export OPENAI_BASE_URL=http://127.0.0.1:18874/v1
export OPENAI_MODEL=qwen2.5-1.5b-instruct
python -m eval.run --output results.json
```

The embedding snapshot was `qdrant/all-MiniLM-L6-v2-onnx@d13954661f83248295ba75c1ed411eef3b7b936e`. The reranker snapshot was `Xenova/ms-marco-MiniLM-L-6-v2@a09144355adeed5f58c8ed011d209bf8ee5a1fec`. The default FastEmbed download can follow upstream changes. Retain the populated cache to reproduce these weights.

## Sources

The snapshot comes from public CPython docstrings exported by [scripts/corpus.py](scripts/corpus.py) on CPython 3.12.10 for Windows. The included [PSF license](corpus/PSF-LICENSE.txt) applies to that material. Each chunk links to the corresponding Python 3.12 reference page. Model weights are fetched separately. [Embedding model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Cross-encoder](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2).
