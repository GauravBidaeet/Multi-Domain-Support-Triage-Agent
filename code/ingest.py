"""
ingest.py — Unified support corpus ingestion pipeline.

Reads markdown files from ./data/, parses frontmatter, filters, fixes metadata,
chunks with LangChain splitters, embeds locally with sentence-transformers,
and stores in a persistent ChromaDB vector database.

Usage:
    pip install -r requirements.txt
    python ingest.py
"""

import os
import re
import json
import time
import logging
import glob
from pathlib import Path

import frontmatter
import chromadb
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)  # one level up from code/

DATA_DIR = os.path.join(REPO_ROOT, "data")
CHROMA_DIR = os.path.join(SCRIPT_DIR, "chroma_db")
DEBUG_JSON = os.path.join(REPO_ROOT, "support_corpus_debug.json")
REFINED_JSON = os.path.join(REPO_ROOT, "support_corpus_refined.json")
ERROR_LOG = os.path.join(REPO_ROOT, "ingest_errors.log")
COLLECTION_NAME = "support_corpus"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_BATCH = 64
CHROMA_BATCH = 500

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
MIN_CHUNK_CHARS = 60

COMPANY_MAP = {
    "claude": "Claude",
    "hackerrank": "HackerRank",
    "visa": "Visa",
}

COMPANY_PREFIX = {
    "Claude": "claude",
    "HackerRank": "hr",
    "Visa": "visa",
}

# Stop words for Visa product-area inference
STOP_WORDS = {
    "how", "to", "a", "an", "the", "in", "for", "of", "and", "or",
    "with", "my", "your", "i", "can", "do", "does", "is", "it", "what",
}

# Product areas considered garbage (case-insensitive)
BAD_PRODUCT_AREAS = {
    "support", "support.md", "index.md", "index",
    "consumer", "merchant", "consumer.md", "merchant.md", "small-business",
}

# ---------------------------------------------------------------------------
# Error logger
# ---------------------------------------------------------------------------

error_logger = logging.getLogger("ingest_errors")
error_logger.setLevel(logging.ERROR)
_fh = logging.FileHandler(ERROR_LOG, mode="w", encoding="utf-8")
_fh.setFormatter(logging.Formatter("%(asctime)s  %(message)s"))
error_logger.addHandler(_fh)

# ---------------------------------------------------------------------------
# Step 1: Parse .md files
# ---------------------------------------------------------------------------

def detect_company(rel_path: str) -> str:
    """Detect company from the first folder segment after data/."""
    first_segment = Path(rel_path).parts[0].lower()
    return COMPANY_MAP.get(first_segment, first_segment.title())


def infer_product_area(breadcrumbs: list | None, rel_path: str) -> str:
    """Infer product area from breadcrumbs or folder path, truncated to 4 words."""
    area = None
    if breadcrumbs and len(breadcrumbs) >= 2:
        area = breadcrumbs[-1]
    else:
        parts = Path(rel_path).parts
        if len(parts) >= 2:
            area = parts[1]
    if area is None:
        area = "General"
    words = str(area).split()
    if len(words) > 4:
        area = " ".join(words[:4])
    return area


def clean_body(body: str) -> str:
    """
    Clean the markdown body:
    - Remove '## Related Articles' section and everything after
    - Remove image lines matching ![...](...)
    - Collapse 3+ consecutive newlines to 2
    """
    # Remove Related Articles section and everything after
    match = re.search(r"^##\s+Related\s+Articles.*", body,
                      re.MULTILINE | re.DOTALL | re.IGNORECASE)
    if match:
        body = body[:match.start()]

    # Remove image lines
    body = re.sub(r"^!\[.*?\]\(.*?\)\s*$", "", body, flags=re.MULTILINE)

    # Collapse excessive newlines
    body = re.sub(r"\n{3,}", "\n\n", body)

    return body.strip()


def parse_file(filepath: str, rel_path: str) -> dict | None:
    """Parse a single .md file. Returns dict or None on error."""
    try:
        post = frontmatter.load(filepath)
    except Exception as e:
        error_logger.error(f"Failed to parse frontmatter: {filepath} — {e}")
        return None

    title = post.metadata.get("title", Path(filepath).stem)
    source_url = post.metadata.get("source_url", "")
    breadcrumbs = post.metadata.get("breadcrumbs", [])

    company = detect_company(rel_path)
    product_area = infer_product_area(breadcrumbs, rel_path)
    body = clean_body(post.content)

    if not body:
        return None

    return {
        "company": company,
        "title": title,
        "source_url": source_url,
        "product_area": product_area,
        "body": body,
    }


def discover_and_parse(
) -> tuple[list[dict], int, int]:
    """
    Discover all .md files, skip index.md, parse each.
    Returns (parsed_docs, skipped_index_count, parse_error_count).
    """
    all_md = sorted(glob.glob(os.path.join(DATA_DIR, "**", "*.md"), recursive=True))
    total_found = len(all_md)

    docs = []
    skipped_index = 0
    parse_errors = 0

    for md_path in all_md:
        # Skip index.md files
        if os.path.basename(md_path).lower() == "index.md":
            skipped_index += 1
            continue

        abs_path = os.path.abspath(md_path)
        rel_path = os.path.relpath(abs_path, DATA_DIR)

        parsed = parse_file(abs_path, rel_path)
        if parsed is None:
            parse_errors += 1
            continue

        docs.append(parsed)

    return docs, total_found, skipped_index, parse_errors


# ---------------------------------------------------------------------------
# Step 2: Pre-Filter
# ---------------------------------------------------------------------------

def pre_filter(docs: list[dict]) -> tuple[list[dict], int, int]:
    """
    Skip docs with missing source_url or garbage product areas.
    Returns (kept, skipped_no_url, skipped_bad_area).
    """
    kept = []
    skipped_no_url = 0
    skipped_bad_area = 0

    for doc in docs:
        if not doc["source_url"].strip():
            skipped_no_url += 1
            continue
        if doc["product_area"].lower().strip() in BAD_PRODUCT_AREAS:
            skipped_bad_area += 1
            continue
        kept.append(doc)

    return kept, skipped_no_url, skipped_bad_area


# ---------------------------------------------------------------------------
# Step 3: Fix Visa Product Areas
# ---------------------------------------------------------------------------

def infer_area_from_title(title: str) -> str:
    """Derive product area from page title by stripping stop words."""
    words = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", title)
    meaningful = [w for w in words if w.lower() not in STOP_WORDS]
    area_words = meaningful[:4]
    if not area_words:
        return "General"
    return " ".join(w.capitalize() for w in area_words)


def fix_visa_areas(docs: list[dict]) -> None:
    """Fix Visa product areas in-place."""
    visa_garbage = {"support", "support.md", "index.md", "index", "",
                    "consumer", "merchant", "consumer.md", "merchant.md",
                    "small-business"}
    for doc in docs:
        if doc["company"] == "Visa":
            if doc["product_area"].lower().strip() in visa_garbage:
                doc["product_area"] = infer_area_from_title(doc["title"])


# ---------------------------------------------------------------------------
# Step 4: LangChain Split (Two-Stage)
# ---------------------------------------------------------------------------

def build_splitters():
    """Create the two-stage splitting pipeline."""
    # Stage 1: Split by semantic boundaries (headings) first.
    # A naive character splitter would mix content from different FAQ sections.
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ],
        strip_headers=False,
    )
    # Stage 2: Safety net for sections that exceed 1000 chars under one heading.
    # 100-char overlap preserves context across split boundaries.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return md_splitter, text_splitter


def split_document(body: str, md_splitter, text_splitter) -> list:
    """Two-stage split: markdown headers → recursive character."""
    md_docs = md_splitter.split_text(body)
    final_docs = []
    for doc in md_docs:
        sub_docs = text_splitter.split_documents([doc])
        final_docs.extend(sub_docs)
    return final_docs


# ---------------------------------------------------------------------------
# Step 5: Build Metadata
# ---------------------------------------------------------------------------

def build_chunk_metadata(base_meta: dict, doc_metadata: dict) -> dict:
    """Merge base metadata with splitter header metadata, add section field."""
    combined = base_meta.copy()
    combined.update(doc_metadata)

    section = (
        doc_metadata.get("Header 3")
        or doc_metadata.get("Header 2")
        or doc_metadata.get("Header 1")
        or base_meta.get("page_title", "")
    )
    combined["section"] = section
    return combined


# ---------------------------------------------------------------------------
# Step 6: Post-Filter
# ---------------------------------------------------------------------------

def is_heading_only(text: str) -> bool:
    """True if every non-empty line starts with #."""
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    if not lines:
        return True
    return all(l.startswith("#") for l in lines)


def post_filter(chunks: list[dict]) -> tuple[list[dict], int, int]:
    """
    Remove too-short, heading-only, and duplicate chunks.
    Returns (kept, skipped_short, skipped_dup).
    """
    kept = []
    skipped_short = 0
    skipped_dup = 0
    seen = set()

    for c in chunks:
        text = c["text"].strip()
        if len(text) < MIN_CHUNK_CHARS:
            skipped_short += 1
            continue
        if is_heading_only(text):
            skipped_short += 1
            continue
        if text in seen:
            skipped_dup += 1
            continue
        seen.add(text)
        kept.append(c)

    return kept, skipped_short, skipped_dup


# ---------------------------------------------------------------------------
# Step 7: Assign IDs
# ---------------------------------------------------------------------------

def assign_ids(chunks: list[dict]) -> None:
    """Assign sequential IDs per company prefix, in-place."""
    counters = {"claude": 0, "hr": 0, "visa": 0}
    for c in chunks:
        company = c["metadata"]["company"]
        prefix = COMPANY_PREFIX.get(company, company.lower()[:5])
        idx = counters.get(prefix, 0)
        c["id"] = f"{prefix}_{idx:05d}"
        counters[prefix] = idx + 1


# ---------------------------------------------------------------------------
# Step 8 & 11: Save JSON
# ---------------------------------------------------------------------------

def save_json(chunks: list[dict], path: str) -> None:
    """Save chunks list to JSON."""
    data = [{"id": c["id"], "text": c["text"], "metadata": c["metadata"]}
            for c in chunks]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Step 9: Embed
# ---------------------------------------------------------------------------

def embed_chunks(chunks: list[dict]) -> tuple[list, set]:
    """
    Embed all chunk texts using sentence-transformers (local, no API key).
    Returns (embeddings_list, failed_indices_set).
    """
    print(f"\nLoading embedding model '{EMBEDDING_MODEL}'...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    texts = [c["text"] for c in chunks]
    total = len(texts)
    print(f"Embedding {total} chunks (batch_size={EMBEDDING_BATCH})...")

    failed_indices = set()
    try:
        embeddings = model.encode(
            texts,
            batch_size=EMBEDDING_BATCH,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        embeddings = [emb.tolist() for emb in embeddings]
    except Exception as e:
        error_logger.error(f"Bulk embedding failed: {e}. Falling back to one-by-one.")
        embeddings = []
        for i, t in enumerate(texts):
            try:
                emb = model.encode([t], convert_to_numpy=True)
                embeddings.append(emb[0].tolist())
            except Exception as e2:
                error_logger.error(f"Embedding failed for chunk {i}: {e2}")
                embeddings.append(None)
                failed_indices.add(i)

    return embeddings, failed_indices


# ---------------------------------------------------------------------------
# Step 10: Store in ChromaDB
# ---------------------------------------------------------------------------

def sanitize_metadata(meta: dict) -> dict:
    """ChromaDB only accepts str/int/float values."""
    clean = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float)):
            clean[k] = v
        elif isinstance(v, bool):
            clean[k] = str(v)
        elif isinstance(v, list):
            clean[k] = ", ".join(str(x) for x in v)
        elif v is None:
            clean[k] = ""
        else:
            clean[k] = str(v)
    return clean


def store_in_chromadb(chunks: list[dict], embeddings: list, failed: set) -> int:
    """Store embedded chunks in ChromaDB. Returns count stored."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Fresh collection
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    store_count = 0
    batch_ids, batch_docs, batch_embs, batch_metas = [], [], [], []

    for idx, chunk in enumerate(chunks):
        if idx in failed or embeddings[idx] is None:
            continue

        batch_ids.append(chunk["id"])
        batch_docs.append(chunk["text"])
        batch_embs.append(embeddings[idx])
        batch_metas.append(sanitize_metadata(chunk["metadata"]))

        if len(batch_ids) >= CHROMA_BATCH:
            collection.add(
                ids=batch_ids,
                documents=batch_docs,
                embeddings=batch_embs,
                metadatas=batch_metas,
            )
            store_count += len(batch_ids)
            batch_ids, batch_docs, batch_embs, batch_metas = [], [], [], []

    # Flush remaining
    if batch_ids:
        collection.add(
            ids=batch_ids,
            documents=batch_docs,
            embeddings=batch_embs,
            metadatas=batch_metas,
        )
        store_count += len(batch_ids)

    return store_count


# ===========================================================================
# Main Pipeline
# ===========================================================================

def main():
    start_time = time.time()

    print("=" * 50)
    print("  Support Corpus Ingestion Pipeline")
    print("=" * 50)

    # ------------------------------------------------------------------
    # Step 1: Parse
    # ------------------------------------------------------------------
    print("\n[Step 1] Parsing .md files...")
    docs, total_found, skipped_index, parse_errors = discover_and_parse()
    print(f"  Found {total_found} .md files")
    print(f"  Skipped {skipped_index} index.md files")
    print(f"  Parse errors: {parse_errors}")
    print(f"  Successfully parsed: {len(docs)} documents")

    # ------------------------------------------------------------------
    # Step 2: Pre-filter
    # ------------------------------------------------------------------
    print("\n[Step 2] Pre-filtering...")
    docs, skipped_no_url, skipped_bad_area = pre_filter(docs)
    print(f"  Skipped (no source_url): {skipped_no_url}")
    print(f"  Skipped (bad product area): {skipped_bad_area}")
    print(f"  Remaining: {len(docs)} documents")

    # ------------------------------------------------------------------
    # Step 3: Fix Visa product areas
    # ------------------------------------------------------------------
    print("\n[Step 3] Fixing Visa product areas...")
    fix_visa_areas(docs)
    print("  Done.")

    # ------------------------------------------------------------------
    # Step 4 & 5: Split + build metadata
    # ------------------------------------------------------------------
    print("\n[Step 4-5] Splitting and building metadata...")
    md_splitter, text_splitter = build_splitters()

    all_chunks = []
    for doc in docs:
        base_meta = {
            "company": doc["company"],
            "product_area": doc["product_area"],
            "source_url": doc["source_url"],
            "page_title": doc["title"],
        }

        split_docs = split_document(doc["body"], md_splitter, text_splitter)

        for sd in split_docs:
            meta = build_chunk_metadata(base_meta, sd.metadata)
            all_chunks.append({
                "text": sd.page_content,
                "metadata": meta,
            })

    print(f"  Produced {len(all_chunks)} chunks after splitting.")

    # ------------------------------------------------------------------
    # Step 6: Post-filter
    # ------------------------------------------------------------------
    print("\n[Step 6] Post-filtering...")
    all_chunks, skipped_short, skipped_dup = post_filter(all_chunks)
    print(f"  Skipped (too short / heading-only): {skipped_short}")
    print(f"  Skipped (duplicates): {skipped_dup}")
    print(f"  Remaining: {len(all_chunks)} chunks")

    # Count per company
    counts = {}
    for c in all_chunks:
        co = c["metadata"]["company"]
        counts[co] = counts.get(co, 0) + 1

    # ------------------------------------------------------------------
    # Step 7: Assign IDs
    # ------------------------------------------------------------------
    print("\n[Step 7] Assigning IDs...")
    assign_ids(all_chunks)
    print("  Done.")

    # ------------------------------------------------------------------
    # Step 8: Save debug JSON (pre-embed snapshot)
    # ------------------------------------------------------------------
    print(f"\n[Step 8] Saving debug JSON → {DEBUG_JSON}")
    save_json(all_chunks, DEBUG_JSON)
    print(f"  Saved {len(all_chunks)} chunks.")

    # ------------------------------------------------------------------
    # Step 9: Embed
    # ------------------------------------------------------------------
    print("\n[Step 9] Embedding...")
    embeddings, failed_indices = embed_chunks(all_chunks)
    embed_ok = len(all_chunks) - len(failed_indices)
    print(f"  Embedded successfully: {embed_ok}")
    if failed_indices:
        print(f"  Embedding failures: {len(failed_indices)}")

    # ------------------------------------------------------------------
    # Step 10: Store in ChromaDB
    # ------------------------------------------------------------------
    print(f"\n[Step 10] Storing in ChromaDB → {CHROMA_DIR}")
    store_count = store_in_chromadb(all_chunks, embeddings, failed_indices)
    print(f"  Stored {store_count} chunks.")

    # ------------------------------------------------------------------
    # Step 11: Save refined JSON (post-embed snapshot)
    # ------------------------------------------------------------------
    # Only include chunks that were successfully stored
    refined_chunks = [c for i, c in enumerate(all_chunks)
                      if i not in failed_indices and embeddings[i] is not None]
    print(f"\n[Step 11] Saving refined JSON → {REFINED_JSON}")
    save_json(refined_chunks, REFINED_JSON)
    print(f"  Saved {len(refined_chunks)} chunks.")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time

    print("\n" + "=" * 50)
    print("  Ingestion Pipeline Complete")
    print("=" * 50)

    print(f"\nPARSING:")
    print(f"  Total .md files found:     {total_found}")
    print(f"  Skipped (index.md):        {skipped_index:>4d}")
    print(f"  Parse errors:              {parse_errors:>4d}")

    print(f"\nPRE-FILTER:")
    print(f"  Skipped (no source_url):   {skipped_no_url:>4d}")
    print(f"  Skipped (bad product area):{skipped_bad_area:>4d}")

    print(f"\nSPLITTING & POST-FILTER:")
    print(f"  Skipped (too short):       {skipped_short:>4d}")
    print(f"  Skipped (duplicates):      {skipped_dup:>4d}")

    print(f"\nFINAL CHUNKS:")
    for company in ["Claude", "HackerRank", "Visa"]:
        print(f"  {company + ':':14s} {counts.get(company, 0):>5d} chunks")
    print(f"  {'Total:':14s} {len(all_chunks):>5d} chunks")

    print(f"\nSTORAGE:")
    print(f"  Embedded successfully:     {embed_ok:>4d}")
    print(f"  Embedding failures:        {len(failed_indices):>4d}")
    print(f"  Stored in ChromaDB:        {store_count:>4d}")

    print(f"\nFILES:")
    print(f"  Debug JSON:    {DEBUG_JSON}")
    print(f"  Refined JSON:  {REFINED_JSON}")
    print(f"  ChromaDB:      {CHROMA_DIR}/")
    print(f"  Time taken:    {elapsed:.1f}s")

    if parse_errors or failed_indices:
        print(f"\n⚠ See {ERROR_LOG} for details on errors.")


if __name__ == "__main__":
    main()
