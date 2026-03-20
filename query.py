#!/usr/bin/env python3
"""
RAG query interface for the Obsidian vault.

Two modes:
1. search(query) — pure vector retrieval, returns relevant chunks with scores
2. ask(query) — full RAG: retrieval + LLM synthesis with source citations

Uses nomic-embed-text for query embedding (with "search_query: " prefix)
and mistral-nemo:12b or llama3.1:8b for generation.
"""

import sys
from pathlib import Path

import chromadb
import ollama
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

# ─── Configuration ───────────────────────────────────────────────────────────

CHROMA_PATH = Path("/Users/alexbeattie/obsidian-rag/chroma_db")
COLLECTION_NAME = "obsidian_docs"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "mistral-nemo:12b"  # Switch to "llama3.1:8b" if you want faster/smaller
TOP_K = 8  # Number of chunks to retrieve

# ─── Retrieval ───────────────────────────────────────────────────────────────


def get_collection():
    """Get the ChromaDB collection."""
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_collection(name=COLLECTION_NAME)


def embed_query(query: str) -> list[float]:
    """
    Embed a query using nomic-embed-text.
    NOTE: "search_query: " prefix, NOT "search_document: ".
    This is the counterpart to the indexing prefix.
    """
    response = ollama.embed(
        model=EMBED_MODEL,
        input=f"search_query: {query}"
    )
    return response["embeddings"][0]


def search(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Pure vector retrieval. Returns top-k chunks ranked by cosine similarity.

    ChromaDB returns distances (lower = more similar for cosine).
    We convert to similarity scores for readability.
    """
    collection = get_collection()
    query_embedding = embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for i in range(len(results["ids"][0])):
        # ChromaDB cosine distance = 1 - cosine_similarity
        distance = results["distances"][0][i]
        similarity = 1.0 - distance

        chunks.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "heading_h1": results["metadatas"][0][i].get("heading_h1", ""),
            "heading_h2": results["metadatas"][0][i].get("heading_h2", ""),
            "similarity": similarity,
        })

    return chunks


def ask(query: str, top_k: int = TOP_K, show_sources: bool = True) -> str:
    """
    Full RAG pipeline: retrieve relevant chunks → feed to LLM → get answer.

    The prompt structure is critical:
    1. System message establishes the LLM as a documentation assistant
    2. Retrieved chunks are injected as numbered [SOURCE N] blocks
    3. The LLM is instructed to cite sources and say "I don't know" if
       the context doesn't contain the answer (reduces hallucination)
    """
    # 1. Retrieve
    chunks = search(query, top_k=top_k)

    if show_sources:
        console.print("\n[dim]─── Retrieved Sources ───[/dim]")
        table = Table(show_header=True, header_style="bold")
        table.add_column("#", width=3)
        table.add_column("Source", style="cyan")
        table.add_column("Section", style="green")
        table.add_column("Score", justify="right", width=6)
        for i, c in enumerate(chunks):
            table.add_row(
                str(i + 1),
                c["source"],
                c["heading_h2"] or c["heading_h1"],
                f"{c['similarity']:.3f}",
            )
        console.print(table)

    # 2. Build context window
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(
            f"[SOURCE {i+1}: {chunk['source']}]\n{chunk['text']}\n"
        )
    context = "\n".join(context_parts)

    # 3. Generate answer
    system_prompt = """You are a documentation assistant for a software engineering team.
You answer questions based ONLY on the provided source documents.

Rules:
- Cite sources using [SOURCE N] notation
- If the sources don't contain enough information, say so explicitly
- Be specific and technical — the user is a senior engineer
- Quote relevant code snippets, commands, or configuration values when present
- If multiple sources give complementary info, synthesize them"""

    user_prompt = f"""Based on the following documentation excerpts, answer this question:

**Question:** {query}

**Documentation:**
{context}

**Answer:**"""

    console.print("\n[dim]─── Generating Answer ───[/dim]\n")

    # Stream the response for better UX
    response_text = ""
    stream = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        stream=True,
    )

    for chunk in stream:
        token = chunk["message"]["content"]
        response_text += token
        print(token, end="", flush=True)

    print()  # newline after streaming
    return response_text


# ─── Interactive CLI ─────────────────────────────────────────────────────────

def interactive():
    """REPL for querying the vault."""
    console.print(Panel(
        "[bold cyan]Obsidian RAG Search[/bold cyan]\n\n"
        "Commands:\n"
        "  [green]<question>[/green]  — RAG answer with sources\n"
        "  [green]/search <query>[/green] — Raw vector search (no LLM)\n"
        "  [green]/model <name>[/green]  — Switch LLM model\n"
        "  [green]/topk <n>[/green]     — Change retrieval count\n"
        "  [green]/quit[/green]         — Exit",
        title="Ready",
    ))

    global LLM_MODEL, TOP_K

    while True:
        try:
            query = console.input("\n[bold]> [/bold]").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not query:
            continue

        if query == "/quit":
            break
        elif query.startswith("/search "):
            raw_query = query[8:].strip()
            chunks = search(raw_query)
            for i, c in enumerate(chunks):
                console.print(Panel(
                    f"[dim]{c['text'][:500]}{'...' if len(c['text']) > 500 else ''}[/dim]",
                    title=f"[cyan]{c['source']}[/cyan] — {c['heading_h2'] or c['heading_h1']}",
                    subtitle=f"Score: {c['similarity']:.3f}",
                ))
        elif query.startswith("/model "):
            LLM_MODEL = query[7:].strip()
            console.print(f"Switched to [green]{LLM_MODEL}[/green]")
        elif query.startswith("/topk "):
            TOP_K = int(query[6:].strip())
            console.print(f"Top-K set to [green]{TOP_K}[/green]")
        else:
            ask(query, top_k=TOP_K)

    console.print("[dim]Bye.[/dim]")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # One-shot mode: python query.py "how does auth work"
        question = " ".join(sys.argv[1:])
        ask(question)
    else:
        interactive()
