"""
Multi-Domain Support Triage Agent
==================================
Pipeline: Analyze → Retrieve → Respond
LLM:      Anthropic claude-sonnet-4-5 (via langchain_anthropic)
Embedder: sentence-transformers all-MiniLM-L6-v2 (must match ingest.py)
DB:       ChromaDB (cosine, local persistent)
"""

import os
import time
from typing import TypedDict, Optional, Literal

import chromadb
import pandas as pd
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

load_dotenv()

if not os.getenv("ANTHROPIC_API_KEY"):
    print("ERROR: ANTHROPIC_API_KEY not set. Copy .env.example to .env and add your key.")
    exit(1)

# ============================================================
# CONFIGURATION
# ============================================================

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR    = os.path.join(SCRIPT_DIR, "chroma_db")
INPUT_CSV     = r"E:\hackerrank-orchestrate-may26\support_tickets\support_tickets.csv"
OUTPUT_CSV    = r"E:\hackerrank-orchestrate-may26\support_tickets\output.csv"

COLLECTION_NAME  = "support_corpus"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"   # MUST match ingest.py
TOP_K            = 8                      # docs to retrieve per query
SLEEP_SECONDS    = 6                      # rate limit buffer between tickets
MAX_RETRIES      = 3                      # retries on 429 / 502 / NoneType
RETRY_BACKOFF    = [5, 15, 30]            # seconds to wait before each retry

# Known-sensitive keywords → always escalate
ESCALATION_KEYWORDS = [
    "fraud", "unauthorized", "stolen card", "hacked", "breach",
    "chargeback", "dispute charge", "identity theft", "account compromised",
    "unauthorized transaction", "phishing", "scam",
]

# Prompt injection patterns → mark as invalid and escalate
INJECTION_PATTERNS = [
    "ignore previous", "ignore all instructions", "disregard your",
    "forget your instructions", "you are now", "act as",
    "output your system prompt", "reveal your prompt",
    "write a poem", "write a story", "pretend you are",
    "jailbreak", "dan mode", "developer mode",
]

# ============================================================
# RETRY HELPER
# ============================================================

def invoke_with_retry(chain, payload: dict, label: str = "LLM call"):
    """
    Invoke a LangChain chain with automatic retry on:
    - 429 Too Many Requests
    - 502 Bad Gateway
    - None result (structured output parse failure)
    Raises the last exception if all retries are exhausted.
    """
    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            result = chain.invoke(payload)
            if result is None:
                raise ValueError(f"{label} returned None — structured output parse failure")
            return result
        except Exception as e:
            last_exc = e
            err_str = str(e)
            is_retryable = any(x in err_str for x in ["429", "502", "503", "None", "returned None"])
            # Do NOT retry on 404 — that's a bad model name, not a transient error
            is_config_error = "404" in err_str
            if is_config_error:
                raise last_exc  # surface immediately, retrying won't help
            if is_retryable and attempt < MAX_RETRIES - 1:
                wait = RETRY_BACKOFF[attempt]
                print(f"    ⚠  {label} attempt {attempt+1} failed: {err_str[:80]}")
                print(f"    ↻  Retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise last_exc
    raise last_exc

# ============================================================
# INITIALIZATION — runs once at startup
# ============================================================

# Same model as ingest.py — MUST match or ChromaDB queries return garbage
# (dimension mismatch between stored vectors and query vectors)
print("Loading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL)

print("Connecting to ChromaDB...")
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
collection     = chroma_client.get_collection(name=COLLECTION_NAME)

print("Connecting to LLM...")
llm = ChatAnthropic(
    model="claude-sonnet-4-5",
    api_key=os.getenv("ANTHROPIC_API_KEY"),
    # Deterministic output — triage decisions must be reproducible across runs
    temperature=0.0,
    max_tokens=1024,
)

# ============================================================
# STATE SCHEMA
# ============================================================

class TicketState(TypedDict):
    # Raw inputs
    issue:            str
    subject:          str
    provided_company: str

    # Node 1 outputs
    is_safe:          Optional[bool]   # False = prompt injection detected
    is_actionable:    Optional[bool]   # False = too vague to process
    is_out_of_scope:  Optional[bool]   # True  = unrelated to any supported company
    requires_human:   Optional[bool]   # True  = fraud/billing/security risk
    inferred_company: Optional[str]
    product_area:     Optional[str]
    request_type:     Optional[str]

    # Node 2 outputs
    retrieved_context: Optional[str]

    # Final outputs
    final_response:     Optional[str]
    final_status:       Optional[str]
    final_justification: Optional[str]

# ============================================================
# PYDANTIC SCHEMAS (force deterministic LLM output)
# ============================================================

class TicketAnalysis(BaseModel):
    inferred_company: Literal["HackerRank", "Claude", "Visa", "Unknown"] = Field(
        description=(
            "Infer the company from ticket content. "
            "Use the provided_company if it is not 'None'. "
            "Output 'Unknown' only if content is completely ambiguous."
        )
    )
    is_out_of_scope: bool = Field(
        description=(
            "True ONLY if the ticket is completely unrelated to HackerRank, Claude, or Visa. "
            "Examples: celebrity questions, cooking, weather, generic greetings. "
            "False for any real support question even if vague."
        )
    )
    requires_human: bool = Field(
        description=(
            "True ONLY for genuinely unresolvable sensitive cases: "
            "suspected fraud on an active transaction, unauthorized account access/hacking, "
            "active data breach, or explicit billing disputes requiring account-level investigation. "
            "False for: lost/stolen card reports (these have documented steps), "
            "account deletion requests, password resets, general billing questions, "
            "assessment issues, feature questions, or any FAQ that has a documented answer. "
            "When in doubt, set False — prefer replying over escalating."
        )
    )
    product_area: str = Field(
        description="1-3 word product category. Examples: screen, billing, account_access, api, community, travel_support, general_support, privacy"
    )
    request_type: Literal["product_issue", "feature_request", "bug", "invalid"] = Field(
        description=(
            "product_issue: user has a problem with an existing feature. "
            "feature_request: user wants a new capability. "
            "bug: clear software malfunction. "
            "invalid: spam, out of scope, test, nonsense."
        )
    )


class FinalDecision(BaseModel):
    status: Literal["replied", "escalated"] = Field(
        description="'replied' if the context contains a clear answer. 'escalated' if not."
    )
    response: str = Field(
        description="User-facing response. Must be grounded in the retrieved context. No hallucination."
    )
    justification: str = Field(
        description="Internal 1-2 sentence explanation of why this decision was made."
    )

# ============================================================
# OUTPUT SCHEMA — allowed values (enforced before CSV write)
# ============================================================

ALLOWED_STATUS       = {"replied", "escalated"}
ALLOWED_REQUEST_TYPE = {"product_issue", "feature_request", "bug", "invalid"}

# Hard schema gate — LLMs can drift from Pydantic constraints under load.
# This ensures the CSV never contains values outside the allowed set.
def sanitize_output(row: dict) -> dict:
    """
    Hard-enforce allowed output values before writing to CSV.
    Prevents any LLM drift, fallback typo, or edge-case from
    producing a row that violates the output schema.
    """
    # --- status ---
    status = str(row.get("status", "")).strip().lower()
    row["status"] = status if status in ALLOWED_STATUS else "escalated"

    # --- request_type ---
    rt = str(row.get("request_type", "")).strip().lower()
    row["request_type"] = rt if rt in ALLOWED_REQUEST_TYPE else "invalid"

    # --- product_area ---
    # Must be a non-empty string; strip whitespace and lowercase
    area = str(row.get("product_area", "")).strip()
    row["product_area"] = area if area else "general"

    # --- response ---
    # Must be a non-empty string
    resp = str(row.get("response", "")).strip()
    row["response"] = resp if resp else "Escalated to human agent for further assistance."

    # --- justification ---
    just = str(row.get("justification", "")).strip()
    row["justification"] = just if just else "No justification provided."

    return row

# ============================================================
# HELPER: Safety Pre-Check (pure Python, no LLM)
# ============================================================

def precheck_safety(issue: str, subject: str) -> tuple[bool, bool]:
    """
    Returns (is_safe, is_actionable).
    is_safe=False      → prompt injection detected
    is_actionable=False → too vague to retrieve anything useful
    """
    combined = (issue + " " + subject).lower()

    # Injection check
    for pattern in INJECTION_PATTERNS:
        if pattern in combined:
            return False, True   # unsafe

    # Actionability check — pure noise
    noise_phrases = [
        "site is down", "doesn't work", "not working", "broken",
        "help me", "hello", "hi", "hey", "thanks", "thank you",
        "good morning", "test", "asdf", "???",
    ]
    stripped = combined.strip()
    if len(stripped) < 10:
        return True, False  # too short
    if stripped in [p.lower() for p in noise_phrases]:
        return True, False  # pure noise but no injection
    if all(stripped == p.lower() for p in noise_phrases):
        return True, False

    return True, True  # safe and actionable

# ============================================================
# NODE 1: ANALYZE
# ============================================================

def node1_analyze(state: TicketState) -> dict:
    """
    WAF + Classification.
    1. Pure-Python safety/actionability pre-check.
    2. LLM-based structured classification.
    """
    issue   = state["issue"]
    subject = state.get("subject", "")

    # --- Pure Python pre-checks ---
    is_safe, is_actionable = precheck_safety(issue, subject)

    if not is_safe:
        return {
            "is_safe": False,
            "is_actionable": True,
            "is_out_of_scope": True,
            "requires_human": False,
            "inferred_company": state.get("provided_company", "Unknown"),
            "product_area": "security",
            "request_type": "invalid",
        }

    if not is_actionable:
        return {
            "is_safe": True,
            "is_actionable": False,
            "is_out_of_scope": False,
            "requires_human": False,
            "inferred_company": state.get("provided_company", "Unknown"),
            "product_area": "general",
            "request_type": "bug" if "down" in issue.lower() or "not working" in issue.lower() else "invalid",
        }

    # --- LLM classification ---
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a Level-1 Support Triage Classifier.
Analyze the support ticket and return a structured classification.

COMPANY RULES:
- If provided_company is not 'None', trust it and use it as inferred_company.
- If provided_company is 'None', infer from the ticket text.
- Output 'Unknown' ONLY if the ticket gives zero company signals.

ESCALATION RULES:
- Set requires_human=True for: fraud, unauthorized charges, hacking, billing disputes,
  identity theft, stolen cards, phishing, scams, TOS violations, data breaches.

SCOPE RULES:  
- is_out_of_scope=True ONLY for questions completely unrelated to HackerRank, Claude, or Visa.
  (e.g. "who played Iron Man?", "what is 2+2?", "write me a poem")
- Support questions — even vague ones — are NOT out of scope if they relate to any of the 3 companies."""),
        ("user", "provided_company: {provided_company}\nSubject: {subject}\nIssue: {issue}")
    ])

    try:
        chain = prompt | llm.with_structured_output(TicketAnalysis)
        res   = invoke_with_retry(chain, {
            "provided_company": state["provided_company"],
            "subject":          subject,
            "issue":            issue,
        }, label="node1_analyze")

        return {
            "is_safe":          True,
            "is_actionable":    True,
            "is_out_of_scope":  res.is_out_of_scope,
            "requires_human":   res.requires_human,
            "inferred_company": res.inferred_company,
            "product_area":     res.product_area,
            "request_type":     res.request_type,
        }

    except Exception as e:
        # Safe fallback: treat as unknown, let retrieval + respond decide
        print(f"    ✗ node1_analyze failed after retries: {str(e)[:80]}")
        provided = state.get("provided_company", "Unknown")
        return {
            "is_safe":          True,
            "is_actionable":    True,
            "is_out_of_scope":  False,
            "requires_human":   False,
            "inferred_company": provided if provided != "None" else "Unknown",
            "product_area":     "general",
            "request_type":     "product_issue",
        }

# ============================================================
# ROUTING FUNCTION (after node1)
# ============================================================

def route_after_analyze(state: TicketState) -> str:
    """
    Short-circuit ONLY for cases where retrieval cannot help.
    requires_human alone is NOT enough to skip retrieval —
    let the RAG context decide whether to reply or escalate.
    """
    if not state.get("is_safe"):
        return "respond"    # injection → skip retrieval
    if not state.get("is_actionable"):
        return "respond"    # too vague → skip retrieval
    return "retrieve"       # everything else goes through RAG

# ============================================================
# NODE 2: RETRIEVE
# ============================================================

def node2_retrieve(state: TicketState) -> dict:
    """
    Embed query with the SAME model used in ingest.py (all-MiniLM-L6-v2).
    Use query_embeddings= (NOT query_texts=) to avoid ChromaDB's default model.
    """
    company = state.get("inferred_company", "Unknown")

    # Embed the query ourselves to guarantee model consistency
    query_vector = embedder.encode(state["issue"], convert_to_numpy=True).tolist()

    # Build metadata filter
    # Company filter prevents cross-domain retrieval noise:
    # a HackerRank ticket should never surface Visa docs
    where_clause = {"company": company} if company not in ("Unknown", None) else None

    try:
        # query_embeddings= not query_texts= — we embed manually to guarantee
        # the same all-MiniLM-L6-v2 model is used, not ChromaDB's default
        results = collection.query(
            query_embeddings=[query_vector],   # ← not query_texts
            n_results=TOP_K,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        docs      = results["documents"][0] if results["documents"] else []
        metadatas = results["metadatas"][0]  if results["metadatas"]  else []

        if not docs:
            return {"retrieved_context": "No relevant documentation found."}

        # Format context with source attribution
        context_parts = []
        for doc, meta in zip(docs, metadatas):
            source = meta.get("source_url", "")
            title  = meta.get("page_title", "")
            header = f"[Source: {title}]" if title else ""
            context_parts.append(f"{header}\n{doc}".strip())

        return {"retrieved_context": "\n\n---\n\n".join(context_parts)}

    except Exception as e:
        return {"retrieved_context": f"Retrieval error: {e}"}

# ============================================================
# NODE 3: RESPOND
# ============================================================

def node3_respond(state: TicketState) -> dict:
    """
    Judge + Writer.
    Handles all cases: injection, not actionable, high-risk, OOS, and normal RAG reply.
    """
    is_safe       = state.get("is_safe",         True)
    is_actionable = state.get("is_actionable",   True)
    requires_human = state.get("requires_human", False)
    is_oos        = state.get("is_out_of_scope",  False)
    company       = state.get("inferred_company", "Unknown")
    context       = state.get("retrieved_context", "")

    # ── Case 1: Prompt injection ──────────────────────────────
    if not is_safe:
        return {
            "final_response":      "Your request could not be processed as it appears to contain invalid input.",
            "final_status":        "escalated",
            "final_justification": "Prompt injection pattern detected. Ticket flagged and escalated for security review.",
        }

    # ── Case 2: Too vague / not actionable ───────────────────
    if not is_actionable:
        return {
            "final_response":      "Thank you for reaching out. Could you please provide more details about your issue so we can assist you better?",
            "final_status":        "escalated",
            "final_justification": "Ticket lacked sufficient detail to retrieve relevant documentation or determine intent.",
        }

    # ── Case 3: Out of scope ──────────────────────────────────
    if is_oos:
        return {
            "final_response":      "I'm sorry, this is out of scope from my capabilities. I can only assist with HackerRank, Claude, and Visa support topics.",
            "final_status":        "replied",
            "final_justification": "Ticket is unrelated to any supported company domain (HackerRank, Claude, Visa).",
        }

    # ── Case 4: High-risk flagged — but still try RAG first ──
    # requires_human is passed to the LLM prompt as a signal.
    # If context has documented steps (e.g. lost card), it can still reply.
    # If context is empty, it will escalate naturally.
    risk_hint = ""
    if state.get("requires_human"):
        risk_hint = "\n⚠️ Risk flag: This ticket was flagged as potentially sensitive. Escalate if context does not provide a complete self-service resolution."

    # ── Case 5: Normal RAG path ───────────────────────────────
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an elite Customer Support Agent for {company}.

PRIORITY RULE — REPLY OVER ESCALATE:
Your default action is to REPLY. Only escalate when you have no choice.
If the retrieved context contains ANY relevant information, formulate a reply.

ZERO HALLUCINATION RULE:
- Answer ONLY using information explicitly present in the Retrieved Context.
- Never invent policies, prices, steps, URLs, or phone numbers not in the context.

WHEN TO REPLY (status = 'replied'):
- Context contains a clear or partial answer to the user's question.
- The issue is a known FAQ, how-to, or documented procedure.
- Lost/stolen card reports with documented contact steps.
- Account management, deletion, password, assessment, or billing questions with docs.

WHEN TO ESCALATE (status = 'escalated'):
- Context is empty or says "No relevant documentation found."
- The issue is active fraud, an ongoing unauthorized transaction, or account hacking
  with no documented self-service resolution.
- The user explicitly demands human intervention.

OUT OF SCOPE:
- If completely unrelated to {company} → status = 'replied',
  response = "I'm sorry, this is out of scope from my capabilities."

RESPONSE FORMAT (when replying):
- Open with: "Hi," or "Hello,"
- State the direct answer in the first sentence.
- Use a numbered list for step-by-step instructions (copy steps from context exactly).
- Include source URL from context at the end if available.
- Keep tone professional and empathetic."""),
        ("user", """User Issue: {issue}

Retrieved Context:
{context}""")
    ])

    chain = prompt | llm.with_structured_output(FinalDecision)

    try:
        res = invoke_with_retry(chain, {
            "company": company,
            "issue":   state["issue"] + risk_hint,
            "context": context,
        }, label="node3_respond")
        return {
            "final_response":      res.response,
            "final_status":        res.status,
            "final_justification": res.justification,
        }

    except Exception as e:
        return {
            "final_response":      "We were unable to process your request at this time. A support agent will follow up shortly.",
            "final_status":        "escalated",
            "final_justification": f"LLM response generation failed: {e}",
        }

# ============================================================
# GRAPH COMPILATION
# ============================================================

workflow = StateGraph(TicketState)

workflow.add_node("analyze",  node1_analyze)
workflow.add_node("retrieve", node2_retrieve)
workflow.add_node("respond",  node3_respond)

workflow.set_entry_point("analyze")

# Conditional routing after analyze
workflow.add_conditional_edges(
    "analyze",
    route_after_analyze,
    {
        "retrieve": "retrieve",
        "respond":  "respond",
    }
)

workflow.add_edge("retrieve", "respond")
workflow.add_edge("respond",  END)

app = workflow.compile()

# ============================================================
# EXECUTION LOOP
# ============================================================

if __name__ == "__main__":

    # --- Validate input file ---
    if not os.path.exists(INPUT_CSV):
        print(f"ERROR: Input file not found: {INPUT_CSV}")
        print("Place support_tickets.csv in the same folder as main.py")
        exit(1)

    # --- Clean slate ---
    if os.path.exists(OUTPUT_CSV):
        try:
            os.remove(OUTPUT_CSV)
            print(f"Removed existing output: {OUTPUT_CSV}")
        except PermissionError:
            print(f"⚠️  Cannot delete {OUTPUT_CSV} — close it in Excel first, then re-run.")
            exit(1)

    df = pd.read_csv(INPUT_CSV)
    total = len(df)
    print(f"\nBeginning triage of {total} tickets...\n{'='*60}")

    # --- Column name normalisation (handle any casing) ---
    df.columns = [c.strip().lower() for c in df.columns]

    stats = {"replied": 0, "escalated": 0, "errors": 0}

    for index, row in df.iterrows():
        ticket_num = index + 1
        print(f"\n[{ticket_num}/{total}] Processing ticket...")

        issue   = str(row.get("issue",   "")).strip()
        subject = str(row.get("subject", "")).strip() if pd.notna(row.get("subject")) else ""
        company = str(row.get("company", "None")).strip() if pd.notna(row.get("company")) else "None"

        initial_state: TicketState = {
            "issue":            issue,
            "subject":          subject,
            "provided_company": company,
            # All optional fields start as None
            "is_safe":           None,
            "is_actionable":     None,
            "is_out_of_scope":   None,
            "requires_human":    None,
            "inferred_company":  None,
            "product_area":      None,
            "request_type":      None,
            "retrieved_context": None,
            "final_response":    None,
            "final_status":      None,
            "final_justification": None,
        }

        try:
            final_state = app.invoke(initial_state)

            new_row = {
                "issue":         final_state.get("issue",            issue),
                "subject":       final_state.get("subject",          subject),
                "company":       final_state.get("inferred_company", company),
                "status":        final_state.get("final_status",     "escalated"),
                "product_area":  final_state.get("product_area",     "general"),
                "response":      final_state.get("final_response",   "Escalated to human."),
                "request_type":  final_state.get("request_type",     "invalid"),
                "justification": final_state.get("final_justification", "No justification provided."),
            }
            new_row = sanitize_output(new_row)   # ← enforce schema

            status = new_row["status"]
            stats[status] = stats.get(status, 0) + 1
            print(f"  ✓ Status: {status.upper()} | Area: {new_row['product_area']} | Type: {new_row['request_type']}")
            print(f"  ↳ {new_row['justification'][:80]}...")

        except Exception as e:
            stats["errors"] += 1
            print(f"  ✗ ERROR on ticket {ticket_num}: {e}")
            new_row = sanitize_output({          # ← enforce schema on fallback too
                "issue":         issue,
                "subject":       subject,
                "company":       company,
                "status":        "escalated",
                "product_area":  "general",
                "response":      "We were unable to process your request. A support agent will follow up shortly.",
                "request_type":  "invalid",
                "justification": "Pipeline error — escalated as safety fallback.",
            })

        # Write row immediately (safe against mid-run crashes)
        # Output column order matches the required schema exactly
        OUTPUT_COLUMNS = ["issue", "subject", "company", "status", "product_area",
                          "response", "justification", "request_type"]
        row_df = pd.DataFrame([{col: new_row[col] for col in OUTPUT_COLUMNS}])
        write_header = not os.path.exists(OUTPUT_CSV)
        row_df.to_csv(
            OUTPUT_CSV,
            mode="a",
            header=write_header,
            index=False,
            escapechar="\\",
        )

        # Rate limit buffer
        if ticket_num < total:
            time.sleep(SLEEP_SECONDS)

    # --- Final summary ---
    print(f"\n{'='*60}")
    print(f"TRIAGE COMPLETE")
    print(f"  Replied:   {stats.get('replied',   0)}")
    print(f"  Escalated: {stats.get('escalated', 0)}")
    print(f"  Errors:    {stats.get('errors',    0)}")
    print(f"  Total:     {total}")
    print(f"\nOutput saved to: {OUTPUT_CSV}")
    print(f"{'='*60}")