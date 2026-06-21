# Medium Article RAG Assistant

## Overview

This project is a RAG-based assistant for answering questions about a Medium articles dataset.

## Tools Used

* **FastAPI** — exposes the API endpoints.
* **LangChain** — used for embeddings, chat model calls, text splitting, and Pinecone integration.
* **Pinecone** — stores the article chunks as vectors and retrieves.
* **Pydantic** — defines the request and response JSON schemas.

## Environment Variables

Create a local `.env` file based on `.env.example`.

Required variables:

```env
OPENAI_API_KEY=
OPENAI_API_BASE=

PINECONE_API_KEY=
PINECONE_INDEX_NAME=
PINECONE_NAMESPACE=
```

## Dataset

The Medium dataset CSV should be placed in:

```text
data/medium-english-50mb.csv
```

## Dependencies

To install dependencies:

```powershell
pip install -r requirements.txt
```

## Ingest Articles into Pinecone

To test with a small subset:

```powershell
python scripts/ingest.py data/medium-english-50mb.csv --limit 50
```

Ingest the full dataset:

```powershell
python scripts/ingest.py data/medium-english-50mb.csv --all
```

can use `--force` to upload to a namespace that isnt empy.\

## Run Locally

Through a terminal, at the `api` directory execute:

```powershell
python -m uvicorn index:app --reload
```

Once the server starts, the API will be available at:

```text
http://127.0.0.1:8000
```

You can verify that the application is running by opening:

```text
http://127.0.0.1:8000/api/stats
```

FastAPI docs:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

### `GET /api/ping`

Health check.

### `GET /api/stats`

Returns the selected RAG configuration.

### `POST /api/prompt`

Input:

```json
{
  "question": "Your question here"
}
```

Output includes:

```json
{
  "response": "...",
  "context": [
    {
      "article_id": "...",
      "title": "...",
      "chunk": "...",
      "score": 0.123
    }
  ],
  "Augmented_prompt": {
    "System": "...",
    "User": "..."
  }
}
```

## Hyperparameters

The final RAG configuration is:

```
chunk_size = 600
overlap_ratio = 0.20
top_k = 12
```

I chose this setting after comparing several configurations, including 600/15/12, 600/20/12, 500/20/13, 600/30/12, and 700/20.
The 600/20/12 setting gave the best balance: the chunks were large enough to preserve useful local context, the 20% overlap helped keep continuity between related passages, and top_k=12 retrieved enough evidence without adding too much unnecessary context.
