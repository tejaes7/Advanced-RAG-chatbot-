# Advanced RAG

[![tests](https://github.com/tejaes7/Advanced-RAG-chatbot-/actions/workflows/ci.yml/badge.svg)](https://github.com/tejaes7/Advanced-RAG-chatbot-/actions/workflows/ci.yml)

Ask questions about your own documents and get answers with their sources.

**Try it: [advanced-rag-evmg.onrender.com](https://advanced-rag-evmg.onrender.com/)** (free server: the first visit after a break takes about a minute)

It searches by meaning and by exact words at the same time, merges the two lists, and has Gemini answer from the best five pieces only. Every part of the search is measured on a public benchmark, and one popular part was switched off because of it.

![The web page: your documents on the left, the chat in the middle, and on the right how the answer was found](docs/page.jpg)

## Results

Search quality on [SciFact](https://github.com/allenai/scifact): 5,183 scientific papers and 300 test questions marked by experts. All settings were chosen on 809 separate training questions.

| Search | nDCG@10 | Recall@5 | Recall@10 |
|---|---|---|---|
| Keywords, every word must match | 0.072 | 0.073 | 0.073 |
| Keywords, BM25 | 0.687 | 0.765 | 0.811 |
| Meaning only | 0.720 | 0.769 | 0.845 |
| **Both, merged (default)** | **0.734** | **0.782** | **0.875** |
| Both, merged, then re-ranked | 0.708 | 0.752 | 0.845 |
| First version of this project | 0.705 | 0.745 | 0.828 |

- **Against the first version: +0.029** nDCG@10 (95% range +0.006 to +0.053, paired bootstrap).
- **Keyword search used to need every word of the question,** and found nothing for 274 of the 300 questions. BM25 fixed that.
- **Adding keywords to meaning: +0.014** (-0.003 to +0.031). That could be luck.
- **The re-ranker made it worse: -0.026** (-0.050 to -0.003), and it takes 0.4 s per question. It was trained on web searches. It lost on the training questions too, so it's off by default.
- **Check against published numbers:** meaning only 0.720, [published 0.713](https://huggingface.co/BAAI/bge-small-en-v1.5); BM25 0.687, [published 0.665](https://arxiv.org/abs/2104.08663).

![Search quality by method](evals/results/search_quality.png)

**Index.** HNSW finds 99.8% of the true ten nearest papers in 3 ms, against 19 ms for checking all 5,183.

**Written answers.** 40 SciFact claims, half supported and half contradicted by a paper. The app had to find the paper and answer yes or no.

- **35 of 40 verdicts match the experts'** (95% range 74% to 95%). Handed the right paper directly, it got 34, so the search isn't what limits it.
- **Its mistakes are mostly cautious.** 4 of the 5 said "not enough information".
- **It never confirmed a claim without evidence.** For 20 such claims it said "not enough information" 16 times and "no, the documents don't say that" 4 times.

Model: `gemini-3.5-flash-lite`, 100 answers, run once.

## How it works

```mermaid
flowchart LR
    subgraph add [Adding a document]
        A[PDF, HTML, Markdown, text] --> B[Read, OCR if needed] --> C[Split into pieces] --> D[384 numbers per piece] --> E[(PostgreSQL + pgvector)]
    end
    subgraph ask [Asking a question]
        Q[Question] --> S[Split into sub-questions] --> V[Search by meaning] & W[Search by words, BM25]
        V & W --> F[Merge by rank] --> G[Gemini answers from the best 5] --> O[Answer + sources]
        F -.-> R[Re-rank, optional] -.-> G
    end
    E -.-> V
    E -.-> W
```

| Step | Choice | Why |
|---|---|---|
| Storage | PostgreSQL with pgvector | Text, vectors, word counts and filters are saved in one transaction |
| Meaning search | bge-small-en-v1.5, HNSW index | Runs on a laptop CPU, 384 numbers per piece |
| Word search | BM25 written in SQL | PostgreSQL's own ranking ignores how rare a word is |
| Merging | Reciprocal Rank Fusion | The two scores are on different scales; positions aren't |
| Re-ranking | MiniLM cross-encoder, off by default | It lowered the score on the training questions |
| Answer | Gemini, structured output | Invented sources are removed, and an answer without a valid source is flagged |

Details that matter:

- **Pieces fit the model.** The splitter counts with the embedding model's own tokenizer and refuses a size the model can't read.
- **Unchanged files are skipped.** The fingerprint covers the text and the settings.
- **Filters still return enough results.** The index keeps searching until enough pieces pass the filter.
- **Documents are untrusted.** Their text is marked as data, uploads keep only the file name, and search text is always passed as a parameter.

## Run it

You need Python 3.13 or newer, Docker, and a free [Gemini API key](https://aistudio.google.com/apikey).

```powershell
git clone https://github.com/tejaes7/Advanced-RAG-chatbot-.git
cd Advanced-RAG-chatbot-
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,evals]"
copy .env.example .env          # then fill in the password and the API key
docker compose up -d

python scripts/ingest.py path\to\documents --edition v1
python scripts/ask.py "What does the handbook say about leave?"

uvicorn advanced_rag.api:app    # web page at http://127.0.0.1:8000, API docs at /docs
```

On the web page you can add several documents, tick the ones to search, and open the exact passage behind each source number. The panel on the right shows what each of the two searches found. To try it at once, add the example document, which is this README.

Each question uses 2 Gemini calls. The free limits differ by model: on 23 December 2026, `gemini-3.8-flash` stopped after 20 calls a day, while the default, `gemini-3.5-flash-lite`, finished the 100-answer test in under 6 minutes. When a limit is hit, the app waits as long as Google asks, or tells you that today's calls are used up.

## Put it online, free

`render.yaml` describes the whole setup: [Render](https://render.com) runs the app and [Neon](https://neon.com) holds the database.

1. Push this repo to your GitHub.
2. In Neon, create a project in Singapore and copy its connection string.
3. In Render, choose New > Blueprint and this repo. Enter the connection string as `DATABASE_URL`, and your `GEMINI_API_KEY`.

The app creates its own tables. With the settings in `render.yaml`, it used at most 332 MB in a test on Windows with a 15-page PDF; the free plan has 512 MB. It sleeps after 15 minutes without visitors, so the first visit then takes about a minute.

## Test it

```powershell
$env:TEST_DATABASE_URL = "postgresql://rag_user:YOUR_PASSWORD@127.0.0.1:5432/advanced_rag"
pytest
```

62 tests. They use a real database in their own schemas and need no API key. Without `TEST_DATABASE_URL`, the database tests are skipped.

## Measure it

Download [SciFact from the BEIR benchmark](https://github.com/beir-cellar/beir) and unzip it to `data/beir/scifact`. It isn't included here because its licence is non-commercial.

```powershell
$env:EVAL_DATABASE_URL = $env:TEST_DATABASE_URL
python -m evals.run_retrieval                 # search quality, about 7 minutes, plus 10 the first time
python -m evals.run_index                     # index accuracy and speed
python -m evals.run_answers --per-label 20    # written answers, about 100 Gemini calls
python -m evals.make_chart
```

Vectors and replies are saved in `.cache`, so a second run is faster and a stopped run continues.

## Limits

- Measured on short scientific abstracts. Test on your own documents before trusting the numbers.
- Each abstract is stored as one piece, so the benchmark doesn't test the splitting. 455 of the 5,183 are longer than the embedding model reads, so their endings are ignored.
- A source shows where an answer came from. It doesn't prove that the answer is right.
- Formulas in PDFs can get garbled when the text is extracted. A square root sign, for example, may come out as another symbol.
- There are no user accounts. If you put it online, anyone with the address can ask, and add or remove documents. Use only documents that may be public.
- Uploads are processed during the request. Many large files need a queue.
