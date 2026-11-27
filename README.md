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

For cited answers, set `OPENAI_API_KEY` and optionally `OPENAI_MODEL` in your shell. Alternatively, point `OPENAI_BASE_URL` at a local OpenAI-compatible chat server that supports JSON responses (the evaluation judge also uses JSON Schema), and set `OPENAI_MODEL` to its served name. The example environment file documents these variables. Only the retrieved passages and question are sent to the generator.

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
  L --> G[Validate evidence IDs]
  G --> A[Cited answer or abstention]
```

**Indexing.** The fixed chunker uses 64 words with 16 words of overlap. The section-aware alternative packs paragraphs within each API heading, up to 72 words, and splits oversized paragraphs. Both preserve source URL, heading, position and stable chunk ID. A content/configuration fingerprint makes unchanged builds a no-op. Changed builds write a new SQLite file and replace the old index after a successful commit.

**Retrieval.** BM25 handles exact identifiers. The 384-dimensional MiniLM encoder supports cosine nearest-neighbor lookup in sqlite-vec. Hybrid search merges up to 12 results per retriever by reciprocal rank fusion (constant 60). The cross-encoder jointly scores the question and each fused candidate before returning the top three. Titles are included in both embedding and lexical representations.

**Generation.** The model chooses one supporting passage or abstains. The renderer copies the text and attaches the chunk ID and source URL from that retrieved record. Empty, malformed or out-of-range selections yield “I don't know.” This constraint makes citations inspectable. A genuine quote can still answer the wrong question, so answer relevance and false answers to unanswerable questions are measured separately.

## Reproducing the benchmark

The [golden set](eval/golden.jsonl) pairs each answerable question with a reference answer, API heading and an identifying evidence substring. The same labels map to different chunk boundaries. A hit requires the heading **and** the evidence text. Retrieval scores average over answerable questions. Recall@3 counts the fraction of relevant chunks retrieved, precision@3 counts relevant results per three slots, and MRR@3 uses the first relevant rank or zero.

The answer benchmark uses the section-aware reranked configuration. A binary LLM judge sees the question, reference, candidate and cited text. Faithfulness requires support for every claim. Relevance requires answering all essential parts. Abstentions have no unsupported claims and earn relevance only for an unanswerable question. Set `JUDGE_MODEL` to use a different model on the same endpoint. The published benchmark is a small in-domain diagnostic; it does not establish accuracy on arbitrary Python questions.

## Sources

The snapshot comes from public CPython docstrings exported by [scripts/corpus.py](scripts/corpus.py) on CPython 3.12.10 for Windows. The included [PSF license](corpus/PSF-LICENSE.txt) applies to that material. Each chunk links to the corresponding Python 3.12 reference page. Model weights are fetched separately. [Embedding model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Cross-encoder](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2).
