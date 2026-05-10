# Support Triage Agent

## Quick Start

**Step 1:** Install dependencies
```bash
pip install -r requirements.txt
```

**Step 2:** Run offline ingestion
```bash
python ingest.py
```

**Step 3:** Run online triage
```bash
python main.py
```

---

## Approach Overview

The solution uses a two-phase architecture:

### Phase A: Offline Ingestion (ingest.py, run once)
- Reads .md files from ./data/ (HackerRank, Claude, Visa support docs)
- Parses YAML frontmatter: title, source_url, breadcrumbs → product_area
- Two-stage LangChain splitting:
  Stage 1: MarkdownHeaderTextSplitter (semantic boundary preservation)
  Stage 2: RecursiveCharacterTextSplitter (1000 char hard limit, 100 overlap)
- Embeds with sentence-transformers

### Phase B: Online Triage (main.py, run per ticket)

  [Input Ticket]
       │
       ▼
  ┌──────────────┐
  │ node1_analyze│  WAF + LLM Classification
  └──────────────┘  (injection check → company inference → risk flag)
       │
       ├── [unsafe / not actionable] ──────────────────────────┐
       │                                                        ▼
       ▼                                               ┌──────────────┐
  ┌──────────────┐                                     │ node3_respond│ → END
  │ node2_retrieve│  ChromaDB RAG                      └──────────────┘
  └──────────────┘  (embed query → filter by company       ▲
       │             → top-8 cosine similarity)             │
       └────────────────────────────────────────────────────┘

State flows as a TypedDict through all nodes.
Pydantic schemas (TicketAnalysis, FinalDecision) force structured LLM output.

---

## Design Decisions

1. Why MarkdownHeaderTextSplitter + RecursiveCharacterTextSplitter?
   Semantic boundaries are preserved first by splitting at headings, ensuring related concepts remain together. The recursive character splitter acts as a safety net with a hard limit of 1000 characters, preventing massive blocks from exceeding embedding limits.

2. Why all-MiniLM-L6-v2 for embeddings?
   This model is fully local and incurs zero API cost. Using the exact same local model for both offline ingestion and online querying prevents dimension mismatch bugs and ensures stable semantic retrieval.

3. Why query_embeddings= instead of query_texts= in ChromaDB?
   By manually generating the query embedding using the loaded `sentence-transformers` model and passing it to ChromaDB via `query_embeddings=`, we guarantee that the identical embedding model is used at query time as was used at ingest time.

4. Why company-filtered ChromaDB queries?
   Filtering reduces cross-domain noise and hallucination risks. A HackerRank ticket should not retrieve Visa documentation even if they happen to share similar keywords or phrasing.

5. Why Pydantic structured output instead of free-text parsing?
   Pydantic schemas enforce a deterministic JSON schema at inference time. This guarantees the LLM outputs exactly what the pipeline expects, eliminating fragile string parsing and RegEx failures.

6. Why sanitize_output() as a final gate?
   This acts as the last-mile enforcement of allowed values before writing to the CSV. Even with structured output, LLMs can occasionally drift; the sanitization function ensures constraints (like specific status strings) are strictly met.

7. Why temperature=0.0?
   Triage decisions must be deterministic, consistent, and reproducible. Triage requires factual grounding and strict adherence to rules, not creative hallucination.

---

## Setup

### Prerequisites
- Python 3.10+
- Anthropic API key (get yours at console.anthropic.com)

### Installation
```bash
pip install -r requirements.txt
```

### Environment
Copy `.env.example` to `.env` and fill in your key:
```bash
cp .env.example .env
```

### Run Ingestion (one-time)
```bash
# Expects ./data/ folder with claude/, hackerrank/, visa/ subfolders
python ingest.py
```
Output: `./chroma_db/`, `support_corpus_debug.json`, `support_corpus_refined.json`

### Run Triage Agent
```bash
# Expects ./support_tickets/support_tickets.csv
python main.py
```
Output: `./support_tickets/output.csv`

---

## Escalation Logic

| Condition | Decision | Node |
|---|---|---|
| Prompt injection detected | escalated | node1 (Python) |
| Ticket too vague (<10 chars or pure noise) | escalated | node1 (Python) |
| Out of scope (unrelated to all 3 companies) | replied (OOS message) | node3 |
| Active fraud / unauthorized account access | escalated | node3 |
| No relevant docs found in ChromaDB | escalated | node3 |
| Documented answer exists in corpus | replied | node3 |

---

## Corpus

Three support domains ingested from pre-crawled markdown:
- **HackerRank**: ~438 articles → ~5011 chunks
- **Claude**: ~322 articles → ~1424 chunks  
- **Visa**: ~14 articles → ~144 chunks

Metadata per chunk: company, product_area, source_url, page_title, section

---

## Output Schema

| Column | Allowed Values |
|---|---|
| status | replied, escalated |
| product_area | free text, 1-3 words |
| response | grounded in corpus only |
| justification | 1-2 sentence routing explanation |
| request_type | product_issue, feature_request, bug, invalid |
