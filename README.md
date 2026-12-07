# ChatBotRAG — evidence lookup for motor insurance PDFs

Insurance policies and regulations spread coverage, exclusions, and claims requirements across several documents. This prototype helps a reader find the relevant passage and inspect its source and page, whether or not they use a language model to summarize it.

## Architecture and decisions

```text
PDFs → page-aware chunks → multilingual embeddings → Chroma index
question → candidate search → distance + keyword reranking → evidence
evidence → cited answer or extractive snippets → source / page in the UI
```

- **Keep page metadata through chunking.** Reviewers can go back to the policy rather than take a generated answer on trust. The index uses 900-character chunks with 120 characters of overlap to reduce breaks at chunk boundaries.
- **Rerank a wider set of candidates.** Multilingual dense retrieval supports cross-language matching; normalized keyword overlap helps prioritize exact policy terms. The reranker weights dense similarity 60% and lexical overlap 40%. These are heuristics, not calibrated probabilities.
- **Separate retrieval from generation.** Extractive mode works without an LLM or API key. Auto mode tries OpenAI if configured, then local Ollama, then extractive output.

## Run locally

Tested with Python 3.13. The following uses the included PDF corpus and creates a separate local index, leaving the tracked demo index alone:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
CHROMA_DIR=index/insurance-demo \
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
python -m streamlit run app.py
```

Select **Build Index** once in the sidebar, then choose **Extractive only**. Ask `What is the maximum coverage for property damage?` and open **Retrieved evidence** to inspect the passages. The first index build downloads the embedding model. If you change the corpus (`DATA_DIR`) or embedding model, choose a new `CHROMA_DIR`. The app will not overwrite a nonempty index.

Optionally copy `.env.example` to `.env` to configure an OpenAI API key or an Ollama model and server. Never commit secrets or confidential PDFs; OpenAI mode sends retrieved passages to its API.

## Tests and benchmark

```bash
python -m unittest -v
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
python benchmark_retrieval.py
```

The offline tests cover PDF ingestion and page metadata, ranking direction, the no-evidence response, and refusal to overwrite an existing index. The benchmark builds a fresh temporary index and compares dense-only retrieval with dense + lexical reranking on the nine demo questions. A hit means at least one result comes from an expected PDF; it doesn't mean the passage or answer is correct.

| Retrieval | Document hit@1 | Document hit@3 |
|---|---:|---:|
| Dense only | 7/9 | 8/9 |
| Dense + lexical | 7/9 | 8/9 |

Reranking did not improve document-level hit rates on this run. Median reranked retrieval was **20.5 ms** after warmup (Ryzen 5 5500U CPU, Python 3.13, Chroma 1.5.9, FastEmbed 0.9.1, multilingual MiniLM, 290 chunks). That excludes indexing and LLM generation. See [demo questions](demo.md) and the [full evaluation proposal](evaluation.md).

## Known limitations

- Three PDFs and nine questions are a smoke benchmark, not a representative test of insurance questions. They do not measure citation accuracy, answer faithfulness, or out-of-scope refusal quality.
- Similarity scores are normalized per query. The relevance slider is a heuristic, not a confidence threshold; an irrelevant passage can still rank highly.
- Text extraction does not perform OCR. Image-only pages need a text layer first.
- The Streamlit prototype is intended for local use, not multi-user hosting with private documents or API keys.
- This is a research prototype, not legal or insurance advice.
