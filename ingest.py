#!/usr/bin/env python3
"""
Obsidian Vault → ChromaDB ingestion pipeline.

Chunking strategy: Split on markdown headings (##, ###) to preserve semantic coherence.
Each chunk carries metadata: source file, heading hierarchy, chunk index.

Embedding model: nomic-embed-text via Ollama (768-dim).
CRITICAL: nomic requires task prefixes — "search_document: " for indexing,
"search_query: " for retrieval. Without these, recall drops ~15-20%.

Vector store: ChromaDB with persistent storage (SQLite + hnswlib on disk).
"""

import os
import re
import hashlib
import time
from pathlib import Path
from typing import Generator

import chromadb
import ollama
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

console = Console()

# ─── Configuration ───────────────────────────────────────────────────────────

VAULT_PATH = Path(
    "/Users/alexbeattie/Library/Mobile Documents/"
    "iCloud~md~obsidian/Documents/OurselfDocs"
)
CHROMA_PATH = Path("/Users/alexbeattie/obsidian-rag/chroma_db")
COLLECTION_NAME = "obsidian_docs"
EMBED_MODEL = "nomic-embed-text"

# Chunk size guardrails. Heading-based splitting produces variable sizes;
# these bounds catch degenerate cases (tiny fragments or massive monoliths).
MIN_CHUNK_CHARS = 150   # Skip fragments shorter than this
MAX_CHUNK_CHARS = 2000  # Split chunks exceeding this (nomic-embed-text context is 8192 tokens)


# ─── Chunking ────────────────────────────────────────────────────────────────

def chunk_markdown(text: str, source_file: str) -> Generator[dict, None, None]:
    """
    Split markdown into chunks at heading boundaries.

    WHY heading-based and not fixed-size:
    - Your Obsidian docs use ## and ### consistently
    - A fixed 500-char window would split mid-paragraph, losing context
    - Heading-based chunks are semantically coherent units
    - Tradeoff: uneven sizes, but MIN/MAX guards handle extremes

    Each chunk gets:
    - id: deterministic hash of content (idempotent re-ingestion)
    - text: the actual content
    - metadata: source file, heading path, position
    """
    # Split on ## or ### headings (keep the heading with its content)
    # Pattern: match lines starting with 2+ # characters
    sections = re.split(r'(?=^#{1,3}\s)', text, flags=re.MULTILINE)

    # Track heading hierarchy for context
    current_h1 = source_file
    current_h2 = ""
    chunk_idx = 0

    for section in sections:
        section = section.strip()
        if not section:
            continue

        # Extract heading if present
        heading_match = re.match(r'^(#{1,3})\s+(.+?)$', section, re.MULTILINE)
        if heading_match:
            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()
            if level == 1:
                current_h1 = heading_text
            elif level == 2:
                current_h2 = heading_text

        # Skip tiny fragments (usually just a heading with no content)
        if len(section) < MIN_CHUNK_CHARS:
            continue
        # If chunk is too large, split on double-newlines (paragraph boundaries)
        if len(section) > MAX_CHUNK_CHARS:
            paragraphs = section.split('\n\n')
            buffer = ""
            for para in paragraphs:
                if len(buffer) + len(para) > MAX_CHUNK_CHARS and buffer:
                    while len(buffer) > MAX_CHUNK_CHARS:
                        yield _make_chunk(buffer[:MAX_CHUNK_CHARS], source_file, current_h1, current_h2, chunk_idx)
                        chunk_idx += 1
                        buffer = buffer[MAX_CHUNK_CHARS:]
                    if buffer and len(buffer) >= MIN_CHUNK_CHARS:
                        yield _make_chunk(buffer, source_file, current_h1, current_h2, chunk_idx)
                        chunk_idx += 1
                    buffer = para
                else:
                    buffer = f"{buffer}\n\n{para}" if buffer else para
            if buffer and len(buffer) >= MIN_CHUNK_CHARS:
                while len(buffer) > MAX_CHUNK_CHARS:
                    yield _make_chunk(buffer[:MAX_CHUNK_CHARS], source_file, current_h1, current_h2, chunk_idx)
                    chunk_idx += 1
                    buffer = buffer[MAX_CHUNK_CHARS:]
                if len(buffer) >= MIN_CHUNK_CHARS:
                    yield _make_chunk(buffer, source_file, current_h1, current_h2, chunk_idx)
                    chunk_idx += 1
        else:
            yield _make_chunk(section, source_file, current_h1, current_h2, chunk_idx)
            chunk_idx += 1


def _make_chunk(text: str, source: str, h1: str, h2: str, idx: int) -> dict:
    """Create a chunk dict with deterministic ID."""
    # Deterministic ID: same content always gets same ID → safe to re-run
    content_hash = hashlib.md5(f"{source}:{idx}:{text[:200]}".encode()).hexdigest()[:12]
    return {
        "id": f"{Path(source).stem}_{idx}_{content_hash}",
        "text": text,
        "metadata": {
            "source": source,
            "heading_h1": h1,
            "heading_h2": h2,
            "chunk_index": idx,
            "char_count": len(text),
        }
    }


# ─── Embedding ───────────────────────────────────────────────────────────────

def embed_texts(texts: list[str], task_prefix: str = "search_document: ") -> list[list[float]]:
    """
    Embed a batch of texts using nomic-embed-text via Ollama.

    CRITICAL DETAIL about nomic-embed-text:
    This model was trained with task-specific prefixes. You MUST prepend:
    - "search_document: " when indexing/storing documents
    - "search_query: " when embedding a user query

    Why: The model learned separate embedding spaces for documents vs queries.
    Without prefixes, the document and query embeddings land in misaligned
    regions of the vector space, degrading recall by ~15-20%.

    This is NOT the case for all embedding models — e.g., OpenAI's
    text-embedding-3-small doesn't use prefixes. It's a nomic-specific design.
    """
    embeddings = []
    for text in texts:
        prefixed = f"{task_prefix}{text}"
        if len(prefixed) > MAX_CHUNK_CHARS:
            prefixed = prefixed[:MAX_CHUNK_CHARS]
        response = ollama.embed(model=EMBED_MODEL, input=prefixed)
        embeddings.append(response["embeddings"][0])
    return embeddings


# ─── Main ingestion ──────────────────────────────────────────────────────────

def ingest():
    """
    Full pipeline: read vault → chunk → embed → store in ChromaDB.

    Idempotent: uses deterministic chunk IDs, so re-running upserts
    rather than duplicating. Safe to run after adding new docs.
    """
    console.print("\n[bold cyan]Obsidian RAG Ingestion Pipeline[/bold cyan]\n")

    # 1. Collect all markdown files (skip .obsidian, LEGACY optional)
    md_files = []
    for root, dirs, files in os.walk(VAULT_PATH):
        # Skip hidden dirs (.obsidian) and optionally LEGACY
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for f in files:
            if f.endswith('.md'):
                md_files.append(os.path.join(root, f))

    console.print(f"Found [green]{len(md_files)}[/green] markdown files")

    # 2. Chunk all files
    all_chunks = []
    for fpath in md_files:
        with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        rel_path = os.path.relpath(fpath, VAULT_PATH)
        for chunk in chunk_markdown(content, rel_path):
            all_chunks.append(chunk)

    console.print(f"Generated [green]{len(all_chunks)}[/green] chunks")

    # Show chunk size distribution
    sizes = [c["metadata"]["char_count"] for c in all_chunks]
    console.print(
        f"  Chunk sizes: min={min(sizes)}, max={max(sizes)}, "
        f"avg={sum(sizes)//len(sizes)}, median={sorted(sizes)[len(sizes)//2]}"
    )

    # 3. Initialize ChromaDB (persistent on disk)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    # Delete and recreate to ensure clean state
    try:
        client.delete_collection(COLLECTION_NAME)
        console.print("[yellow]Deleted existing collection (clean rebuild)[/yellow]")
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",  # cosine similarity — standard for text retrieval
            # HNSW params: M=16 (connections per node), ef=100 (search beam width)
            # For 130 docs / ~500 chunks, defaults are fine. You'd tune these
            # for 100K+ vectors where recall vs speed tradeoff matters.
        }
    )

    # 4. Embed and store in batches
    BATCH_SIZE = 20  # Ollama handles one at a time anyway, but batching ChromaDB writes

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Embedding & storing...", total=len(all_chunks))

        for i in range(0, len(all_chunks), BATCH_SIZE):
            batch = all_chunks[i:i + BATCH_SIZE]
            texts = [c["text"] for c in batch]
            ids = [c["id"] for c in batch]
            metadatas = [c["metadata"] for c in batch]

            embeddings = embed_texts(texts, task_prefix="search_document: ")

            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
            progress.update(task, advance=len(batch))

    console.print(f"\n[bold green]✓ Ingested {collection.count()} chunks into ChromaDB[/bold green]")
    console.print(f"  Stored at: {CHROMA_PATH}\n")


if __name__ == "__main__":
    start = time.time()
    ingest()
    elapsed = time.time() - start
    console.print(f"[dim]Total time: {elapsed:.1f}s[/dim]")
