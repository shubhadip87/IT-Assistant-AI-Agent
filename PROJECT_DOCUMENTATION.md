# Project Documentation: Agentic AI – IT Support Assistant

## Objective
Build a modular IT support assistant that answers knowledge-base questions, looks up demo tickets and prepares tickets for creation after explicit user confirmation.

## Technology stack
Python, Streamlit, LangGraph, LangChain OpenAI integration, OpenAI chat model, OpenAI text embeddings, FAISS, BM25, SQLite and pytest.

## Memory design
**Short-term conversation memory:** The LangGraph SQLite checkpointer persists messages, an incremental summary, and graph state by `thread_id`. The model receives the summary plus the 10 most recent completed Q&A turns and current tool interaction. The same thread can recall earlier user questions; Clear / New conversation and sign-out delete that thread's checkpoint.

**Long-term user memory:** `memory/long_term_memory.py` stores explicit user-approved facts in the `user_memories` SQLite table keyed by `user_id`. This memory is independent of conversation threads, is loaded at the start of each turn and added to the model's system context, and can be listed, selectively forgotten or cleared.

**Streamlit UI state:** Used for rendering chat messages and current session identifiers; it is not the durable memory store.

## RAG design
PDF, Markdown, Word (`.docx`) and plain-text (`.txt`) loading (with IDs, titles, filenames and page numbers where available) → recursive overlapping chunking → OpenAI embeddings → FAISS semantic search and BM25 lexical search → Reciprocal Rank Fusion → relevance threshold on cosine similarity → retrieved context passed to the LLM. If no chunk passes the threshold the answer is "not available". Final factual sentences are matched to retrieved chunks with TF-IDF and cited inline using their source filenames (up to two files per sentence).

## Agent workflow
User message (after Employee-ID sign-in) → request router and memory retrieval → scope classifier (out-of-domain → fixed reply) → OpenAI agent (first call forced to knowledge_search for IT questions) → tool execution and result processing → response guardrail (grounding, citation check, leak/secret check) → final response with sources. Ticket creation uses prepare/preview → explicit yes/no confirmation → deterministic SQLite insert.

## Privacy and security
The demo imports its 30 employee records from `employees.csv` into SQLite. The last five CSV rows receive the `it_admin` role and the remaining employees receive the `employee` role. The user types an Employee ID, which is matched against the employee database; this identifies the user and gives the role, but it is not real authentication (no password or second factor). IT Admins can view all tickets and update ticket status through the admin dashboard. Each update is recorded in `ticket_status_history` with old/new status, admin ID, timestamp and note. Long-term memory is opt-in via `Remember that ...`; obvious credentials/secrets are rejected. Production requires authenticated identity, per-user authorization, secure key storage, retention/deletion policy, stronger sensitive-data detection and audit logging.

## Operational notes
OpenAI API calls require an API key and incur usage charges. The OpenAI embedding index is stored separately from the Ollama index; rebuild it with `python build_index.py`. SQLite files and API keys are excluded from the ZIP and `.gitignore`.


## Four-hour ticket escalation

A fourth tool, `ticket_escalation`, allows an employee to escalate an existing unresolved ticket after four hours from its creation timestamp. The database layer enforces the rule using UTC timestamps, calculates the remaining wait time for early requests, verifies ticket ownership, and prevents duplicate escalation. Successful escalation updates the same ticket to `Escalated` and records the escalation timestamp and reason. Existing databases are upgraded automatically with two nullable columns: `escalated_at` and `escalation_note`.


## Employee directory and IT Admin Dashboard

Employee data is loaded from `employees.csv` using the columns `employee_id`, `name`, `department` and `email_id`. The importer updates the SQLite employee directory at application startup. It assigns `it_admin` to the final five records in CSV order and `employee` to all other records. The Streamlit app asks for the Employee ID in the chat and matches it against the imported active employees.

The IT Admin Dashboard is displayed when the verified Employee ID belongs to one of the five admins. It lists all tickets and provides a controlled status update form with an optional note. The database function validates the selected profile's role before applying an update. Each update is appended to `ticket_status_history`, providing a simple audit trail for the project demonstration. Matching an ID is not a secure login mechanism.


## Ticket update and closure workflow

IT Admins (identified by their Employee ID) use the dedicated LangGraph `ticket_update` tool (also available from the IT Admin Dashboard) to change ticket status and add notes. Employees can use `ticket_close_request` to request closure only after the ticket is Resolved. This changes the status to `Closure Requested`; it does not close the ticket. An IT Admin must then use `ticket_update` to set the final `Closed` status. The database validates role, ticket ownership and the closure-request prerequisite, and records both admin updates and employee closure requests in `ticket_status_history`.


## Guardrails and citations (added)

Input guardrails (`utils/guardrails.py`) reject empty or over-long messages, prompt-injection phrases and pasted secrets before the message is stored or sent to OpenAI. A scope classifier node routes out-of-domain questions to a fixed reply. `knowledge_search` returns both the text for the model and an artifact listing the retrieved articles (ID, title, file, page and chunk text); only chunks above `MIN_RELEVANCE_SCORE` are returned. The output guardrail (`agent/output_guard.py`) replaces ungrounded answers with the fixed "not available" reply, removes unverified citations, adds sentence-level TF-IDF citations using retrieved source filenames, blocks system-prompt leakage (canary string) and redacts API-key-like strings. The UI builds its Sources panel from the retrieval artifacts rather than from model text. Limits: pattern-based detection is not exhaustive, TF-IDF matching can miss semantic paraphrases or match on shared keywords, the classifier adds one small model call per message, and the relevance threshold must be calibrated against the real embedding model.
