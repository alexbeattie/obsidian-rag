# Obsidian RAG

Local RAG system for querying the OurselfDocs Obsidian vault. Fully offline — no API keys, no cloud services.

## Stack

| Component | Tool | Why this one |
|-----------|------|--------------|
| Embeddings | `nomic-embed-text` via Ollama (768-dim) | Best open-source retrieval embeddings at this size. Outperforms OpenAI `text-embedding-3-small` on MTEB. |
| Vector DB | ChromaDB (persistent, on-disk) | Zero-config, no Postgres process needed. Persists to SQLite + hnswlib. |
| LLM | `mistral-nemo:12b` via Ollama (default) | Good balance of quality and speed for RAG synthesis. Swap to `llama3.1:8b` for faster responses. |
| Chunking | Heading-based (markdown `#`/`##`/`###`) | Preserves semantic coherence vs arbitrary fixed-size windows. |
| MCP Server | FastMCP (stdio transport) | Exposes tools to Cursor/Claude Code for agent-driven vault queries. |

## Prerequisites

- **Ollama** running locally with these models pulled:
  ```
  ollama pull nomic-embed-text
  ollama pull mistral-nemo:12b   # or llama3.1:8b
  ```
- **Python 3.13** (ChromaDB has issues with 3.14)

## Setup

```bash
cd ~/obsidian-rag
source .venv/bin/activate
```

The venv already has all dependencies: `chromadb`, `ollama`, `rich`.

## Usage

### Ingest the vault

Reads all `.md` files from the Obsidian vault, chunks by heading boundaries, embeds with nomic-embed-text, stores in ChromaDB.

```bash
python ingest.py
```

Idempotent — uses deterministic chunk IDs, so re-running after adding/editing docs upserts cleanly. Full re-index takes ~3 minutes for ~4,700 chunks.

### Query (interactive REPL)

```bash
python query.py
```

Type a question to get a RAG-grounded answer with source citations. The LLM streams its response.

### Query (one-shot)

```bash
python query.py "how does the auth system work"
```

### REPL commands

| Command | Effect |
|---------|--------|
| `<question>` | Full RAG: retrieve + LLM answer with `[SOURCE N]` citations |
| `/search <query>` | Vector-only retrieval — shows matching chunks with similarity scores, no LLM |
| `/model <name>` | Switch LLM (e.g., `/model llama3.1:8b`) |
| `/topk <n>` | Change number of retrieved chunks (default: 8) |
| `/quit` | Exit |

### MCP Server (for Cursor / Claude Code)

Expose the vault as MCP tools so your coding agent can query your notes during development.

```bash
python mcp_server.py
```

To configure in Cursor, add to `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "obsidian-rag": {
      "command": "/path/to/obsidian-rag/.venv/bin/python",
      "args": ["/path/to/obsidian-rag/mcp_server.py"]
    }
  }
}
```

**Available tools:**

| Tool | What it does |
|------|-------------|
| `search_vault(query, top_k)` | Vector-only retrieval — returns matching chunks with similarity scores |
| `ask_vault(question, top_k)` | Full RAG — retrieves context, sends to LLM, returns answer with `[SOURCE N]` citations |

## Architecture

```
┌─────────────────────────────────────────────────┐
│                   ingest.py                      │
│                                                  │
│  Obsidian vault (.md files)                      │
│       │                                          │
│       ▼                                          │
│  Heading-based chunker                           │
│  (split on #/##/###, 150–2000 char bounds)       │
│       │                                          │
│       ▼                                          │
│  nomic-embed-text (Ollama)                       │
│  prefix: "search_document: "                     │
│       │                                          │
│       ▼                                          │
│  ChromaDB (cosine similarity, HNSW index)        │
│  persisted to ~/obsidian-rag/chroma_db/          │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│                   query.py                       │
│                                                  │
│  User question                                   │
│       │                                          │
│       ▼                                          │
│  nomic-embed-text (Ollama)                       │
│  prefix: "search_query: "    ← MUST differ       │
│       │                        from ingest prefix │
│       ▼                                          │
│  ChromaDB top-k retrieval (default k=8)          │
│       │                                          │
│       ▼                                          │
│  Context assembly: [SOURCE 1]...[SOURCE N]       │
│       │                                          │
│       ▼                                          │
│  LLM generation (mistral-nemo:12b, streaming)    │
│  System prompt: cite sources, don't hallucinate  │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│                 mcp_server.py                    │
│                                                  │
│  Cursor / Claude Code / any MCP client           │
│       │                                          │
│       ▼                                          │
│  search_vault(query) → vector retrieval          │
│  ask_vault(question) → full RAG + LLM answer     │
│       │                                          │
│       ▼                                          │
│  Reuses query.py internals over stdio transport  │
└─────────────────────────────────────────────────┘
```

## Key design details

### nomic-embed-text task prefixes

This model was trained with asymmetric task prefixes. You **must** use:
- `"search_document: "` when embedding documents for storage
- `"search_query: "` when embedding a user query

Without these prefixes, document and query embeddings land in misaligned regions of the vector space and recall drops ~15-20%. This is specific to nomic — not all embedding models require this.

### Chunking strategy

Splits on markdown headings (`#`, `##`, `###`) rather than fixed character windows. This keeps each chunk as a semantically coherent unit (one section = one chunk). Guardrails:
- **MIN_CHUNK_CHARS = 150** — drops fragments too small to be useful (bare headings, etc.)
- **MAX_CHUNK_CHARS = 2000** — hard-splits oversized sections at paragraph (`\n\n`) boundaries, then at character boundaries as a last resort. Keeps everything within nomic's 8192-token context.

### Chunk IDs

Deterministic: `{filename_stem}_{chunk_index}_{md5_hash[:12]}`. Re-running ingestion upserts rather than duplicating. Safe to run repeatedly.

### ChromaDB config

- **Distance metric:** cosine (standard for text retrieval)
- **Index:** HNSW with default params (M=16, ef_construction=100). At ~4,700 vectors these defaults are fine. Tune M and ef for 100K+ vector collections.
- **Persistence:** SQLite metadata + hnswlib binary at `~/obsidian-rag/chroma_db/`

## Current stats

```
Files indexed:  268
Chunks stored:  4,711
Chunk sizes:    min=150, max=2000, avg=517, median=365
Ingest time:    ~3 minutes
Query latency:  ~50ms embed + <5ms retrieval + LLM generation
```

## Extending

**Auto-reindex on file changes:** Add `watchdog` to monitor the vault path and trigger `ingest()` on `.md` file modifications.

**Hybrid search (BM25 + vector):** ChromaDB supports `where` metadata filters. For exact-term queries (file codes like `06c`, specific error messages), combine keyword filtering with vector similarity.

**MCP server:** ✓ Implemented — see `mcp_server.py`. Exposes `search_vault` and `ask_vault` as MCP tools for Cursor and Claude Code.

**Swap to pgvector:** If you want to consolidate with your existing Postgres setup, replace ChromaDB calls with `pgvector` — the embedding and chunking layers are identical, only the storage/retrieval interface changes.
