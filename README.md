# Multi-Domain Support Triage Agent

A terminal-based AI agent that triages support tickets across **HackerRank**, **Claude**, and **Visa** using a RAG pipeline grounded strictly in the provided support corpus.

---

## Contents

1. [Architecture](#architecture)
2. [Design Decisions](#design-decisions)
3. [Folder Structure](#folder-structure)
4. [Setup](#setup)
5. [Running the Agent](#running-the-agent)
6. [Escalation Logic](#escalation-logic)
7. [Output Schema](#output-schema)
8. [Corpus](#corpus)

---

## Architecture

The system operates in two strict phases:

### Phase A — Offline Ingestion (`ingest.py`, run once)

Builds the vector database brain from the raw markdown corpus.

```
./data/ markdown files
        │
        ▼
Parse YAML frontmatter       → title, source_url, breadcrumbs, body
        │
        ▼
Pre-filter                   → skip index.md, missing URLs, bad product areas
        │
        ▼
Fix Visa product areas       → infer from page_title when metadata is missing
        │
        ▼
Stage 1: MarkdownHeaderTextSplitter    → split by semantic heading boundaries
Stage 2: RecursiveCharacterTextSplitter → hard cap at 1000 chars, 100 overlap
        │
        ▼
Post-filter                  → drop chunks < 60 chars, heading-only, duplicates
        │
        ▼
Embed — all-MiniLM-L6-v2    → local model, no API cost, 384-dim vectors
        │
        ▼
Store in ChromaDB            → cosine similarity, metadata: company/product_area/source_url
        │
        ▼
Save debug + refined JSON    → support_corpus_debug.json, support_corpus_refined.json
```

### Phase B — Online Triage (`main.py`, run per ticket)

A LangGraph `StateGraph` passes a shared `TicketState` dictionary through three nodes:

```
[Input Ticket: issue, subject, company]
        │
        ▼
┌─────────────────────────────────┐
│ node1_analyze                   │  Pure Python WAF + LLM (TicketAnalysis schema)
│  · Injection pattern check      │  → inferred_company, product_area,
│  · Noise / actionability check  │    request_type, is_out_of_scope,
│  · Company inference            │    requires_human, is_safe, is_actionable
│  · Risk classification          │
└─────────────────────────────────┘
        │
        ├── [unsafe OR not actionable] ──────────────────────────────┐
        │                                                            ▼
        ▼                                                   ┌────────────────┐
┌─────────────────────────────────┐                         │  node3_respond │ → END
│ node2_retrieve                  │                         └────────────────┘
│  · Embed query (all-MiniLM-L6-v2)│                               ▲
│  · query_embeddings= (not texts) │                               │
│  · Company metadata filter       │──────────────────────────────┘
│  · Top-8 cosine similarity       │
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│ node3_respond                   │  LLM (FinalDecision schema)
│  · Context grounding check      │  → status, response, justification
│  · Reply or escalate decision   │
│  · Zero hallucination policy    │
│  · sanitize_output() gate       │
└─────────────────────────────────┘
        │
        ▼
output.csv row: status · product_area · response · justification · request_type
```

---

## Design Decisions

**1. Why MarkdownHeaderTextSplitter + RecursiveCharacterTextSplitter?**
Support articles are structured by headings. A naive character splitter would mix content from different FAQ sections (e.g. "Refund Policy" blending into "API Limits"). The Markdown splitter respects semantic boundaries first; the recursive splitter acts as a safety net for sections that exceed 1000 characters under a single heading.

**2. Why `all-MiniLM-L6-v2` for embeddings?**
It runs fully locally — no API key, no cost, no rate limits. Crucially, the **same model is used at ingest time and query time**, which prevents the vector dimension mismatch bug that occurs when ChromaDB's default model differs from the stored vectors.

**3. Why `query_embeddings=` instead of `query_texts=` in ChromaDB?**
`query_texts=` triggers ChromaDB's internal default embedding model, which may differ from `all-MiniLM-L6-v2`. Embedding the query manually and passing `query_embeddings=` guarantees consistency with the stored vectors.

**4. Why company-filtered ChromaDB queries?**
A HackerRank ticket should never retrieve Visa documentation even if keyword similarity is high. The `where={"company": inferred_company}` filter eliminates cross-domain retrieval noise entirely.

**5. Why Pydantic structured output instead of free-text parsing?**
`with_structured_output(TicketAnalysis)` forces the LLM to return a strict JSON schema at inference time. This eliminates fragile string parsing and guarantees field types without post-processing.

**6. Why `sanitize_output()` as a final gate?**
LLMs can occasionally drift from Pydantic constraints under load or rate-limit retries. The sanitizer hard-enforces allowed values (`replied`/`escalated`, `product_issue`/`feature_request`/`bug`/`invalid`) before any row is written to the CSV.

**7. Why `temperature=0.0`?**
Triage decisions must be deterministic and reproducible across runs. Creative variation is a liability here, not a feature.

**8. Why `invoke_with_retry()` with backoff `[5, 15, 30]`s?**
The NVIDIA NIM free tier enforces rate limits. Structured output occasionally returns `None` on malformed LLM responses. A three-attempt retry with progressive backoff handles both 429 errors and parse failures without crashing the pipeline.

---

## Folder Structure

```
code/
├── ingest.py                    # Phase A: one-time corpus ingestion pipeline
├── main.py                      # Phase B: LangGraph triage agent
├── requirements.txt             # Pinned dependencies
├── .env                         # Your secrets (gitignored)
├── .env.example                 # Template — copy to .env
├── chroma_db/                   # Built by ingest.py — persistent vector store
├── support_corpus_debug.json    # Pre-embed chunk snapshot (built by ingest.py)
└── support_corpus_refined.json  # Post-embed chunk snapshot (built by ingest.py)
```

---

## Setup

### Prerequisites

- Python 3.10+
- NVIDIA NIM API key — get one free at [build.nvidia.com](https://build.nvidia.com)

### Install Dependencies

```bash
cd code/
pip install -r requirements.txt
```

### Configure Environment

```bash
cp .env.example .env
# Open .env and paste your NVIDIA_API_KEY
```

Your `.env` file should contain:

```
NVIDIA_API_KEY=nvapi-your-key-here
```

---

## Running the Agent

### Step 1 — Build the Corpus (one-time only)

```bash
cd code/
python ingest.py
```

**Expects:** `../data/` folder with `claude/`, `hackerrank/`, `visa/` subfolders containing `.md` files.

**Produces:**
- `./chroma_db/` — persistent ChromaDB vector store
- `support_corpus_debug.json` — pre-embed snapshot for inspection
- `support_corpus_refined.json` — post-embed snapshot

> Skip this step if `chroma_db/` already exists.

### Step 2 — Run the Triage Agent

```bash
python main.py
```

**Expects:** `../support_tickets/support_tickets.csv` with columns: `issue`, `subject`, `company`

**Produces:** `../support_tickets/output.csv` with all five output columns

**Live terminal output per ticket:**
```
[1/29] Processing ticket...
  ✓ Status: REPLIED | Area: Account Management | Type: product_issue
  ↳ The user asked about deleting their account. Context from Claude docs...
```

---

## Escalation Logic

| Condition | Decision | Where Decided |
|---|---|---|
| Prompt injection detected | `escalated` | node1 — pure Python |
| Ticket under 10 chars or pure noise | `escalated` | node1 — pure Python |
| Completely unrelated to all 3 companies | `replied` (OOS message) | node3 — LLM |
| Active fraud / unauthorized access with no documented resolution | `escalated` | node3 — LLM |
| ChromaDB returns no relevant documents | `escalated` | node3 — LLM |
| Documented answer exists in the corpus | `replied` | node3 — LLM |

The agent defaults to **reply over escalate** — if the corpus contains any relevant information, it attempts a grounded response rather than deferring to a human.

---

## Output Schema

| Column | Allowed Values |
|---|---|
| `status` | `replied`, `escalated` |
| `product_area` | free text, 1–3 words (e.g. `account_management`, `billing`, `screen`) |
| `response` | user-facing answer grounded strictly in the support corpus |
| `justification` | 1–2 sentence internal explanation of the routing decision |
| `request_type` | `product_issue`, `feature_request`, `bug`, `invalid` |

All values are validated by `sanitize_output()` before being written to the CSV.

---

## Corpus

Pre-scraped support documentation stored as markdown files under `../data/`:

| Company | Articles | Chunks (approx.) |
|---|---|---|
| HackerRank | ~438 | ~3400 |
| Claude | ~322 | ~1800 |
| Visa | ~14 | ~140 |
| **Total** | **~774** | **~5400** |

Each chunk carries metadata: `company`, `product_area`, `source_url`, `page_title`, `section`, and markdown header fields (`Header 1`, `Header 2`, `Header 3`).
