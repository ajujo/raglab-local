"""CLI for the document manager.

Provides commands to manage ingested documents, including listing,
adding, deleting, tagging, and searching.
"""

import json
from pathlib import Path

import typer
from rich.console import Console

from rag_lab.config import (
    DATA_DIR,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_VERSION,
    SPARSE_FORMAT_VERSION,
)
from rag_lab.doc_manager.doc_store import DocManager

app = typer.Typer(
    name="doc-manager",
    help="Manage ingested documents in the RAG system.",
)

console = Console()


@app.command()
def list():
    """List all ingested documents with their metadata."""
    manager = DocManager()
    documents = manager.list_documents()

    if not documents:
        console.print("[bold yellow]No documents found.[/bold yellow]")
        return

    console.print(f"\n[bold cyan]📚 Ingested Documents ({len(documents)})[/bold cyan]\n")
    for doc in documents:
        tags_str = f" [{doc['tags']}]" if doc['tags'] else ""
        console.print(
            f"  [bold]{doc['doc_id']}[/bold] | {doc['chunk_count']} chunks | "
            f"{doc['size']} bytes | {doc['hash']} {tags_str}"
        )


@app.command()
def add(file_path: str):
    """Add a new document to the RAG system (full pipeline: clean → chunk → embed → store)."""
    path = Path(file_path)
    manager = DocManager()

    if not path.exists():
        console.print(f"[bold red]File not found: {file_path}[/bold red]")
        raise typer.Exit(1)

    # Check for duplicate by hash
    file_hash = manager.compute_hash(path)
    if manager.get_document(path.stem):
        console.print(f"[bold yellow]⚠️ Document already exists (duplicate hash)[/bold yellow]")
        return

    # Phase 1: Clean
    from rag_lab.ingest.cleaner import clean_document
    console.print(f"[bold cyan]🧹 Cleaning: {path.name}[/bold cyan]")
    cleaned_path = clean_document(path)

    # Phase 2: Chunking
    from rag_lab.chunking.splitter import chunk_document
    from rag_lab.config import CHUNK_MAX_TOKENS, CHUNK_OVERLAP
    console.print(f"[bold cyan]✂️ Chunking...[/bold cyan]")
    cleaned_text = cleaned_path.read_text(encoding="utf-8")
    chunks = chunk_document(
        cleaned_text,
        doc_id=path.stem,
        max_tokens=CHUNK_MAX_TOKENS,
        overlap=CHUNK_OVERLAP,
    )
    console.print(f"[bold green]Created {len(chunks)} chunks[/bold green]")

    # Phase 3: Embedding
    from rag_lab.embedding.encoder import encode_chunks
    from rag_lab.config import EMBEDDING_BATCH_SIZE, EMBEDDING_DEVICE
    import numpy as np
    device = EMBEDDING_DEVICE
    console.print(f"[bold cyan]🔢 Generating embeddings on {device}...[/bold cyan]")
    chunk_dicts = [chunk.to_dict() for chunk in chunks]
    dense_embeddings, sparse_embeddings = encode_chunks(
        chunk_dicts,
        batch_size=EMBEDDING_BATCH_SIZE,
        device=device,
    )

    # Enrich chunk dicts with sparse BLOBs and model version
    for chunk_d in chunk_dicts:
        sparse = sparse_embeddings.get(chunk_d["chunk_id"], {})
        if sparse:
            chunk_d["sparse_tokens"] = np.array(list(sparse.keys()), dtype=np.int32).tobytes()
            chunk_d["sparse_weights"] = np.array(list(sparse.values()), dtype=np.float32).tobytes()
        else:
            chunk_d["sparse_tokens"] = None
            chunk_d["sparse_weights"] = None
        chunk_d["embedding_model_name"] = EMBEDDING_MODEL
        chunk_d["embedding_model_version"] = EMBEDDING_MODEL_VERSION
        chunk_d["embedding_dim"] = EMBEDDING_DIM
        chunk_d["sparse_format_version"] = SPARSE_FORMAT_VERSION

    # Phase 4: Storage
    from rag_lab.storage.vector_store import VectorStore
    from rag_lab.storage.docstore import DocStore
    from rag_lab.ingest.manifest import create_manifest

    console.print("[bold cyan]💾 Storing...[/bold cyan]")

    # ChromaDB
    vector_store = VectorStore()
    vector_store.initialize()
    vector_store.add(
        ids=[c.get("chunk_id", "") for c in chunk_dicts],
        embeddings=dense_embeddings,
        documents=[c.get("text", "") for c in chunk_dicts],
        metadatas=[{"heading_path": c.get("heading_path", ""), "doc_id": c.get("doc_id", "")} for c in chunk_dicts],
    )

    # Docstore (includes sparse BLOBs + FTS5)
    doc_store = DocStore()
    doc_store.add(chunk_dicts)

    # Manifest
    create_manifest(path, cleaned_path, force=True)

    # Register in doc_manager
    manager.add_document(path, chunk_count=len(chunks))

    console.print(f"[bold green]✅ Document added and ingested: {path.name} ({len(chunks)} chunks)[/bold green]")


@app.command()
def delete(doc_id: str):
    """Delete a document and all its chunks from the system."""
    manager = DocManager()
    deleted = manager.delete_document(doc_id)

    if deleted:
        console.print(f"[bold green]✅ Document deleted: {doc_id}[/bold green]")
    else:
        console.print(f"[bold red]Document not found: {doc_id}[/bold red]")


@app.command()
def tag(doc_id: str, tag_name: str):
    """Assign a tag to a document."""
    manager = DocManager()
    success = manager.assign_tag(doc_id, tag_name)

    if success:
        console.print(f"[bold green]✅ Tag '{tag_name}' assigned to {doc_id}[/bold green]")
    else:
        console.print(f"[bold red]Document not found: {doc_id}[/bold red]")


@app.command()
def untag(doc_id: str, tag_name: str):
    """Remove a tag from a document."""
    manager = DocManager()
    success = manager.remove_tag(doc_id, tag_name)

    if success:
        console.print(f"[bold green]✅ Tag '{tag_name}' removed from {doc_id}[/bold green]")
    else:
        console.print(f"[bold yellow]Tag not found or document doesn't exist[/bold yellow]")


@app.command()
def search(query: str):
    """Search documents by name, path, or tags."""
    manager = DocManager()
    results = manager.search_documents(query)

    if not results:
        console.print(f"[bold yellow]No documents match: {query}[/bold yellow]")
        return

    console.print(f"\n[bold cyan]🔍 Search Results ({len(results)})[/bold cyan]\n")
    for doc in results:
        tags_str = f" [{doc['tags']}]" if doc['tags'] else ""
        console.print(
            f"  [bold]{doc['doc_id']}[/bold] | {doc['chunk_count']} chunks | "
            f"{doc['size']} bytes {tags_str}"
        )


@app.command()
def collections():
    """List all tags/collections in the system."""
    manager = DocManager()
    tags = manager.list_all_tags()

    if not tags:
        console.print("[bold yellow]No tags found.[/bold yellow]")
        return

    console.print(f"\n[bold cyan]🏷️ Tags/Collections ({len(tags)})[/bold cyan]\n")
    for tag in tags:
        console.print(f"  • {tag}")


@app.command()
def info(doc_id: str):
    """Show detailed information about a document."""
    manager = DocManager()
    doc = manager.get_document(doc_id)

    if not doc:
        console.print(f"[bold red]Document not found: {doc_id}[/bold red]")
        return

    console.print(f"\n[bold cyan]📄 Document Info: {doc_id}[/bold cyan]\n")
    console.print(f"  Path      : {doc['path']}")
    console.print(f"  Hash      : {doc['hash']}")
    console.print(f"  Size      : {doc['size']} bytes")
    console.print(f"  Chunks    : {doc['chunk_count']}")
    console.print(f"  Ingested  : {doc['ingested_at']}")
    console.print(f"  Tags      : {', '.join(doc['tags']) if doc['tags'] else '(none)'}")


@app.command()
def migrate():
    """Migrate existing documents from ingested.jsonl to the doc manager."""
    manager = DocManager()
    manifest_path = Path(DATA_DIR) / "ingested.jsonl"

    if not manifest_path.exists():
        console.print(f"[bold red]Manifest not found: {manifest_path}[/bold red]")
        raise typer.Exit(1)

    migrated = 0
    skipped = 0
    for line in manifest_path.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        doc_id = entry["doc_id"]
        file_path = Path(entry["path"])

        if file_path.exists():
            added = manager.add_document(file_path)
            if added:
                migrated += 1

            # Always update chunk count from docstore
            from rag_lab.storage.docstore import DocStore
            try:
                ds = DocStore()
                ds.initialize()
                chunk_count = ds.count_chunks(doc_id)
                manager.update_chunk_count(doc_id, chunk_count)
                ds.close()
            except Exception as e:
                console.print(f"[bold red]Failed to get chunk count for {doc_id}: {e}[/bold red]")
            skipped += 1
        else:
            console.print(f"[bold yellow]⚠️ File not found: {file_path}[/bold yellow]")
            skipped += 1

    console.print(f"\n[bold green]✅ Migrated: {migrated}[/bold green]")
    console.print(f"[bold yellow]Updated/Skipped: {skipped}[/bold yellow]\n")


@app.command()
def interactive():
    """Launch the interactive menu-based interface."""
    from rag_lab.doc_manager.interactive import interactive_mode
    interactive_mode()


if __name__ == "__main__":
    app()
