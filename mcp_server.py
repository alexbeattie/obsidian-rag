#!/usr/bin/env python3
"""
MCP Server for Obsidian RAG.

Exposes the vault's vector search and RAG Q&A as Model Context Protocol tools,
so coding agents (Cursor, Claude Code, etc.) can query your Obsidian notes
directly during development sessions.

Tools:
  - search_vault: Pure vector retrieval — returns matching chunks with scores
  - ask_vault: Full RAG — retrieval + LLM synthesis with source citations

Run:
  python mcp_server.py              # stdio transport (for Cursor/Claude Code)

Configure in Cursor (.cursor/mcp.json):
  {
    "mcpServers": {
      "obsidian-rag": {
        "command": "/Users/you/obsidian-rag/.venv/bin/python",
        "args": ["/Users/you/obsidian-rag/mcp_server.py"]
      }
    }
  }
"""

from pathlib import Path

import chromadb
import ollama
from mcp.server.fastmcp import FastMCP

# ─── Configuration ───────────────────────────────────────────────────────────

CHROMA_PATH = Path("/Users/alexbeattie/obsidian-rag/chroma_db")
COLLECTION_NAME = "obsidian_docs"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "mistral-nemo:12b"

mcp = FastMCP(
    "obsidian-rag",
    instructions="Search and query an Obsidian vault using RAG (vector search + LLM)",
)

# ─── Shared helpers ──────────────────────────────────────────────────────────


def _get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_collection(name=COLLECTION_NAME)


def _embed_query(query: str) -> list[float]:
    response = ollama.embed(
        model=EMBED_MODEL,
        input=f"search_query: {query}",
    )
    return response["embeddings"][0]


def _search(query: str, top_k: int = 8) -> list[dict]:
    collection = _get_collection()
    query_embedding = _embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]
        similarity = 1.0 - distance
        chunks.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "heading_h1": results["metadatas"][0][i].get("heading_h1", ""),
            "heading_h2": results["metadatas"][0][i].get("heading_h2", ""),
            "similarity": round(similarity, 4),
        })
    return chunks


# ─── MCP Tools ───────────────────────────────────────────────────────────────


@mcp.tool()
def search_vault(query: str, top_k: int = 5) -> str:
    """Search the Obsidian vault using vector similarity.

    Returns the most relevant document chunks ranked by cosine similarity.
    Use this for quick lookups — no LLM involved, just retrieval.

    Args:
        query: What to search for (natural language)
        top_k: Number of results to return (default 5)
    """
    chunks = _search(query, top_k=top_k)

    parts = []
    for i, c in enumerate(chunks):
        section = c["heading_h2"] or c["heading_h1"]
        parts.append(
            f"### Result {i + 1} (score: {c['similarity']})\n"
            f"**Source:** {c['source']} > {section}\n\n"
            f"{c['text']}\n"
        )
    return "\n---\n".join(parts) if parts else "No results found."


@mcp.tool()
def ask_vault(question: str, top_k: int = 8) -> str:
    """Ask a question and get an answer grounded in the Obsidian vault.

    Retrieves relevant chunks via vector search, then sends them to an LLM
    to synthesize an answer with [SOURCE N] citations. The LLM will only
    answer based on retrieved content — it won't hallucinate.

    Args:
        question: The question to answer (natural language)
        top_k: Number of source chunks to retrieve for context (default 8)
    """
    chunks = _search(question, top_k=top_k)

    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(
            f"[SOURCE {i + 1}: {chunk['source']}]\n{chunk['text']}\n"
        )
    context = "\n".join(context_parts)

    system_prompt = (
        "You are a documentation assistant for a software engineering team. "
        "You answer questions based ONLY on the provided source documents.\n\n"
        "Rules:\n"
        "- Cite sources using [SOURCE N] notation\n"
        "- If the sources don't contain enough information, say so explicitly\n"
        "- Be specific and technical\n"
        "- Quote relevant code snippets, commands, or configuration values when present\n"
        "- If multiple sources give complementary info, synthesize them"
    )

    user_prompt = (
        f"Based on the following documentation excerpts, answer this question:\n\n"
        f"**Question:** {question}\n\n"
        f"**Documentation:**\n{context}\n\n"
        f"**Answer:**"
    )

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    answer = response["message"]["content"]

    source_list = "\n".join(
        f"  [{i + 1}] {c['source']} (score: {c['similarity']})"
        for i, c in enumerate(chunks)
    )

    return f"{answer}\n\n---\n**Sources used:**\n{source_list}"


if __name__ == "__main__":
    mcp.run()
