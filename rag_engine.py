"""
Milestone 2 — RAG Engine
=========================
ChromaDB-backed vector store for semantic resume search.
"""

import hashlib
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions

from config import CHROMA_DB_DIR, COLLECTION_NAME, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RESULTS
from file_tools import get_all_resumes_with_content


# ── Embedding & Client Setup ────────────────────────────────────────────


def _get_chroma_client() -> chromadb.ClientAPI:
    """Get a persistent ChromaDB client."""
    return chromadb.PersistentClient(path=str(CHROMA_DB_DIR))


def _get_embedding_function():
    """Get the default SentenceTransformer embedding function."""
    return embedding_functions.DefaultEmbeddingFunction()


def get_collection() -> chromadb.Collection:
    """Get or create the resumes collection."""
    client = _get_chroma_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )


# ── Text Chunking ───────────────────────────────────────────────────────


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping chunks for embedding.
    Uses sentence-aware splitting to avoid breaking mid-sentence.
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    sentences = text.replace("\n", " ").split(". ")
    current_chunk = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        candidate = f"{current_chunk}. {sentence}" if current_chunk else sentence

        if len(candidate) > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            # Overlap: keep the tail of the current chunk
            words = current_chunk.split()
            overlap_words = words[-min(len(words), overlap // 5) :] if overlap > 0 else []
            current_chunk = " ".join(overlap_words) + " " + sentence
        else:
            current_chunk = candidate

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks if chunks else [text]


# ── Indexing ─────────────────────────────────────────────────────────────


def index_resumes(resumes: Optional[list[dict]] = None, force_reindex: bool = False) -> dict:
    """
    Index all resumes into ChromaDB.
    Returns stats about the indexing operation.
    """
    collection = get_collection()

    # Check existing documents
    existing = collection.get()
    existing_ids = set(existing["ids"]) if existing["ids"] else set()

    if resumes is None:
        resumes = get_all_resumes_with_content()
    stats = {"total_resumes": len(resumes), "indexed": 0, "skipped": 0, "chunks_added": 0}

    for resume in resumes:
        chunks = chunk_text(resume["content"])

        for i, chunk in enumerate(chunks):
            doc_id = f"{resume['id']}_chunk_{i}"
            content_hash = hashlib.md5(chunk.encode()).hexdigest()

            if doc_id in existing_ids and not force_reindex:
                stats["skipped"] += 1
                continue

            collection.upsert(
                documents=[chunk],
                ids=[doc_id],
                metadatas=[
                    {
                        "resume_id": resume["id"],
                        "candidate_name": resume["name"],
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                        "content_hash": content_hash,
                        "source_file": resume["filename"],
                    }
                ],
            )
            stats["chunks_added"] += 1

        stats["indexed"] += 1

    return stats


# ── Search ───────────────────────────────────────────────────────────────


def search_resumes(query: str, top_k: int = TOP_K_RESULTS) -> list[dict]:
    """
    Semantic search across indexed resumes.
    Returns list of matches with scores, candidate info, and content.
    """
    collection = get_collection()

    # Check if collection has documents
    count = collection.count()
    if count == 0:
        print("⚠ No resumes indexed. Indexing now...")
        index_resumes()

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    # Deduplicate by resume_id and keep the best match
    seen_resumes: dict[str, dict] = {}
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        resume_id = meta["resume_id"]
        similarity = 1 - dist  # cosine distance to similarity

        if resume_id not in seen_resumes or similarity > seen_resumes[resume_id]["similarity_score"]:
            seen_resumes[resume_id] = {
                "resume_id": resume_id,
                "candidate_name": meta["candidate_name"],
                "similarity_score": round(similarity, 4),
                "matched_content": doc[:500],
                "source_file": meta["source_file"],
            }

    # Sort by similarity score descending
    return sorted(seen_resumes.values(), key=lambda x: x["similarity_score"], reverse=True)


def search_by_skills(skills: list[str], top_k: int = TOP_K_RESULTS) -> list[dict]:
    """Search resumes matching a list of required skills."""
    query = f"Candidate with experience in: {', '.join(skills)}"
    return search_resumes(query, top_k)


def get_resume_by_id(resume_id: str) -> Optional[dict]:
    """Retrieve all chunks for a specific resume from ChromaDB."""
    collection = get_collection()
    results = collection.get(
        where={"resume_id": resume_id},
        include=["documents", "metadatas"],
    )

    if not results["ids"]:
        return None

    # Reconstruct full resume from chunks
    chunks_with_index = []
    for doc, meta in zip(results["documents"], results["metadatas"]):
        chunks_with_index.append((meta["chunk_index"], doc))

    chunks_with_index.sort(key=lambda x: x[0])
    full_content = "\n".join(chunk for _, chunk in chunks_with_index)

    return {
        "resume_id": resume_id,
        "candidate_name": results["metadatas"][0]["candidate_name"],
        "content": full_content,
        "source_file": results["metadatas"][0]["source_file"],
    }


def reset_index():
    """Delete and recreate the ChromaDB collection."""
    client = _get_chroma_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    return get_collection()
